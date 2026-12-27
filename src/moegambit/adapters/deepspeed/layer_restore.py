"""One-shot, demand-driven H2D restore for AutoEP replacement workers."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)
_KEYS = ("w1", "w2", "w3")


@dataclass
class _Layer:
    name: str
    module: Any
    sources: tuple[torch.Tensor, ...]
    destinations: tuple[torch.Tensor, ...]
    pointers: tuple[int, ...]
    event: Any = None


class _CudaCopies:
    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        # Order after initialization of the existing ZeRO flat buffers.
        self.stream.wait_stream(torch.cuda.current_stream(device))

    def enqueue(self, layer):
        with torch.cuda.stream(self.stream), torch.no_grad():
            for dst, src in zip(layer.destinations, layer.sources):
                dst.copy_(src, non_blocking=True)
                dst.record_stream(self.stream)
            return self.stream.record_event()

    def wait(self, event):
        # Each consuming stream needs its own wait, including recomputation.
        torch.cuda.current_stream(self.device).wait_event(event)

    def finish(self):
        self.stream.synchronize()


def supports_layer_restore(engine):
    """Only ZeRO-1/2 with independent FP32 masters can defer model copies."""
    return (
        torch.cuda.is_available()
        and engine.has_moe_layers
        and engine.zero_optimization_stage() in (1, 2)
        and engine.zero_load_from_fp32_weights()
        and not engine.zero_nvme_offload_optimizer()
        and not engine.load_universal_checkpoint()
        and not getattr(engine.optimizer, "cpu_offload", False)
        and hasattr(engine.optimizer, "_restore_from_bit16_weights")
    )


class ExpertLayerRestore:
    """Capture validated CPU weights without replacing any Parameter objects.

    The consumer is DeepSpeed GroupedExperts. The checkpoint loader has
    already resolved the tag, rank, module path and expert ownership.
    """

    def __init__(self, model, device, *, copies_factory=_CudaCopies):
        self.model = model
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._factory = copies_factory
        self._copies = None
        self._layers = []
        self._handles = []
        self._failed = False
        self._armed = False
        self._closed = False
        self._drained = False
        self._captured = False
        self._visited = set()
        self.nbytes = 0

    @property
    def count(self):
        return len(self._layers)

    def _eligible(self, src, dst):
        return (
            isinstance(src, torch.Tensor)
            and src.device.type == "cpu" and src.is_pinned()
            and src.is_contiguous() and dst.is_contiguous()
            and src.shape == dst.shape and src.dtype == dst.dtype
            and dst.device == self.device and dst.ndim == 3
            and src.is_floating_point() and dst.requires_grad
            and getattr(dst, "ds_zero_placement_family", None) == "autoep_expert"
        )

    def _capture(self, module, state, prefix, metadata, *unused):
        if metadata.get("assign_to_params_buffers"):
            raise RuntimeError("layer restore requires in-place checkpoint loading")
        sources = tuple(state.get(prefix + key) for key in _KEYS)
        destinations = tuple(getattr(module, key) for key in _KEYS)
        if not all(self._eligible(s, d) for s, d in zip(sources, destinations)):
            return  # Leave the complete layer to normal strict state loading.
        if any(layer.module is module for layer in self._layers):
            raise RuntimeError(f"duplicate expert load: {prefix}")
        pointers = tuple(p.data_ptr() for p in destinations)
        self._layers.append(_Layer(prefix, module, sources, destinations, pointers))
        self.nbytes += sum(s.numel() * s.element_size() for s in sources)
        # PyTorch's strict loader still checks all keys. Self-copies preserve
        # the exact parameter views that ZeRO linked to the master shards.
        for key, dst in zip(_KEYS, destinations):
            state[prefix + key] = dst.detach()

    @contextmanager
    def capture(self, optimizer, expert_type):
        if self._closed or self._armed or self._captured:
            raise RuntimeError("expert capture is single-use")
        self._captured = True
        handles = []
        # DeepSpeed can fall back to rebuilding masters from bit16 weights
        # when the ZeRO checkpoint is missing. Those weights are not ready.
        original = optimizer._restore_from_bit16_weights
        instance_override = "_restore_from_bit16_weights" in vars(optimizer)

        def guard(*args, **kwargs):
            if self._layers:
                raise RuntimeError("deferred experts require checkpointed FP32 masters")
            return original(*args, **kwargs)

        optimizer._restore_from_bit16_weights = guard
        try:
            for module in self.model.modules():
                if isinstance(module, expert_type):
                    handles.append(module.register_load_state_dict_pre_hook(self._capture))
            yield
        except BaseException:
            self.close()
            raise
        finally:
            for handle in handles:
                handle.remove()
            if instance_override:
                optimizer._restore_from_bit16_weights = original
            else:
                del optimizer._restore_from_bit16_weights

    def _enqueue(self, index):
        layer = self._layers[index]
        for key, dst, ptr in zip(_KEYS, layer.destinations, layer.pointers):
            if getattr(layer.module, key) is not dst or dst.data_ptr() != ptr:
                raise RuntimeError(f"expert destination changed: {layer.name}{key}")
        if layer.event is None:
            layer.event = self._copies.enqueue(layer)

    def _before(self, index):
        if self._failed or self._closed:
            raise RuntimeError("expert restore is no longer usable")
        try:
            self._enqueue(index)
            self._copies.wait(self._layers[index].event)
            if index not in self._visited:
                self._visited.add(index)
                if index + 1 < self.count:
                    self._enqueue(index + 1)
        except BaseException:
            self._failed = True
            raise

    def arm(self):
        if self._closed or self._armed or not self.count:
            raise RuntimeError("invalid expert restore activation")
        self._armed = True
        try:
            self._copies = self._factory(self.device)
            for i, layer in enumerate(self._layers):
                self._handles.append(layer.module.register_forward_pre_hook(
                    lambda module, inputs, index=i: self._before(index), prepend=True))
                self._handles.append(layer.module.register_state_dict_pre_hook(
                    lambda *args: self._before_export()))
            self._enqueue(0)
        except BaseException:
            self._failed = True
            self.close()
            raise

    def _before_export(self):
        if not self._drained:
            self.drain()

    def drain(self):
        """Also materialize unvisited layers before export or optimizer mutation."""
        if self._failed or not self._armed or self._closed:
            raise RuntimeError("cannot commit incomplete expert restore")
        try:
            for index in range(self.count):
                self._enqueue(index)
            if not self._drained:
                self._copies.finish()
                self._drained = True
        except BaseException:
            self._failed = True
            raise

    def complete(self):
        self.drain()
        logger.warning("GPU_LAYER_RESTORE complete layers=%d visited=%d bytes=%d",
                    self.count, len(self._visited), self.nbytes)
        self._release()

    def _release(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._layers.clear()
        self._copies = None
        self._closed = True

    def close(self):
        """Discard the plan only when abandoning the replacement."""
        try:
            if self._copies is not None:
                self._copies.finish()
        finally:
            self._release()
