"""Use the repository's actual GroupedExperts on CPU and optionally CUDA."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch.utils.checkpoint import checkpoint

from moegambit.adapters.deepspeed import (
    checkpoint_commit, hybrid_restore, inprocess_recovery, integration, layer_restore, zero2,
)


def _experts():
    path = Path(__file__).resolve().parents[2] / "DeepSpeed/deepspeed/moe/ep_experts.py"
    spec = importlib.util.spec_from_file_location("test_experts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.GroupedExperts


Experts = _experts()


class Model(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            Experts(4, 8, 2, use_grouped_mm=False) for _ in range(3)
        )
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.to(device)
        with torch.no_grad():
            for layer in self.layers:
                for param in layer.parameters():
                    param.ds_zero_placement_family = "autoep_expert"
                    param.uniform_(-0.5, 0.5)

    def forward(self, x):
        counts = torch.tensor([2, 2], device=x.device)
        for layer in self.layers:
            x = x + checkpoint(layer, x, counts, use_reentrant=False)
        return x * self.scale


class SimulatedCopies:
    """Hold copies until a stream wait to expose missing dependencies."""
    def __init__(self, device):
        self.queued = []
        self.waits = []
        self.pending = {}

    def enqueue(self, layer):
        self.queued.append(layer.name)
        self.pending[layer.name] = layer
        return layer.name

    def wait(self, event):
        self.waits.append(event)
        if event in self.pending:
            layer = self.pending.pop(event)
            with torch.no_grad():
                for dst, src in zip(layer.destinations, layer.sources):
                    dst.copy_(src)

    def finish(self):
        for name in list(self.pending):
            self.wait(name)


class CPUPlan(layer_restore.ExpertLayerRestore):
    def __init__(self, model, device):
        super().__init__(model, device, copies_factory=SimulatedCopies)

    def _eligible(self, src, dst):
        return src is not None and src.shape == dst.shape and src.dtype == dst.dtype


class Optimizer:
    def _restore_from_bit16_weights(self):
        pytest.fail("read uninitialized weights")


def plan_for(model, state):
    plan = CPUPlan(model, "cpu")
    with plan.capture(Optimizer(), Experts):
        model.load_state_dict(state)
    plan.arm()
    return plan


def check_update(model, reference, plan):
    x = torch.rand(4, 4, device=model.scale.device, requires_grad=True)
    y = model(x)
    target = reference(x.detach().clone().requires_grad_())
    assert torch.equal(y, target)
    y.sum().backward()
    target.sum().backward()
    plan.complete()
    for p, q in zip(model.parameters(), reference.parameters()):
        assert torch.equal(p.grad, q.grad)
    for net in (model, reference):
        torch.optim.AdamW(net.parameters(), lr=0.01).step()
    for p, q in zip(model.parameters(), reference.parameters()):
        assert torch.equal(p, q)
    assert not any(m._forward_pre_hooks or m._state_dict_pre_hooks
                   or m._load_state_dict_pre_hooks for m in model.layers)


def test_order_recompute_and_update():
    model, reference = Model(), Model()
    pointers = [p.data_ptr() for p in model.parameters()]
    state = reference.state_dict()
    plan = plan_for(model, state)
    copies = plan._copies
    assert copies.queued == ["layers.0."]
    assert not torch.equal(model.layers[-1].w1, reference.layers[-1].w1)
    check_update(model, reference, plan)
    assert copies.queued == ["layers.0.", "layers.1.", "layers.2."]
    assert copies.waits[:3] == copies.queued and len(copies.waits) >= 6
    assert pointers == [p.data_ptr() for p in model.parameters()]
    assert torch.equal(state["layers.0.w1"], reference.layers[0].w1)


def test_out_of_order_and_export_flush_unvisited_layers():
    model, reference = Model(), Model()
    plan = plan_for(model, reference.state_dict())
    x, counts = torch.rand(4, 4), torch.tensor([2, 2])
    assert torch.equal(model.layers[2](x, counts), reference.layers[2](x, counts))
    assert plan._copies.queued == ["layers.0.", "layers.2."]
    saved = model.state_dict()
    for key, value in reference.state_dict().items():
        assert torch.equal(saved[key], value)
    plan.complete()


def test_partial_cache_keeps_pageable_layer_eager(monkeypatch):
    model, reference = Model(), Model()
    plan = CPUPlan(model, "cpu")
    monkeypatch.setattr(plan, "_eligible", lambda src, dst: dst is not model.layers[1].w2)
    with plan.capture(Optimizer(), Experts):
        model.load_state_dict(reference.state_dict())
    assert plan.count == 2
    assert torch.equal(model.layers[1].w1, reference.layers[1].w1)
    plan.arm()
    check_update(model, reference, plan)


@pytest.mark.parametrize("failure", ["bit16", "missing", "bad_shape"])
def test_capture_fails_closed_and_restores_hooks(failure):
    model, state = Model(), Model().state_dict()
    plan, optimizer = CPUPlan(model, "cpu"), Optimizer()
    if failure == "missing":
        del state["layers.2.w1"]
    elif failure == "bad_shape":
        state["layers.2.w1"] = torch.empty(5)
    with pytest.raises(RuntimeError):
        with plan.capture(optimizer, Experts):
            model.load_state_dict(state)
            optimizer._restore_from_bit16_weights()
    assert not vars(optimizer)
    assert plan.count == 0
    assert not any(m._load_state_dict_pre_hooks for m in model.layers)


def test_transfer_failure_blocks_update(monkeypatch):
    model = Model()
    plan = plan_for(model, Model().state_dict())
    def fail(layer):
        raise RuntimeError("failed transfer")
    monkeypatch.setattr(plan._copies, "enqueue", fail)
    with pytest.raises(RuntimeError, match="failed transfer"):
        model(torch.rand(4, 4))
    with pytest.raises(RuntimeError, match="incomplete"):
        plan.complete()
    plan.close()
    assert not any(m._forward_pre_hooks for m in model.layers)


@pytest.mark.parametrize("failure", ["epoch", "step", "gate", None])
@pytest.mark.parametrize("overlap", [False, True])
def test_replacement_and_first_update_gate(monkeypatch, tmp_path, failure, overlap):
    monkeypatch.setenv("MOEGAMBIT_ZERO2_REPLICA_OVERLAP", str(int(overlap)))
    model, reference = Model(), Model()
    history = []
    optimizer = Optimizer()
    def load(path, tag):
        assert tag == "global_step10"
        model.load_state_dict(reference.state_dict())
        engine.global_steps = 10
        return path, {}

    def update():
        history.append("update")
        engine.global_steps += 1

    engine = SimpleNamespace(module=model, global_steps=0, device="cpu", optimizer=optimizer,
                             _take_model_step=update, load_checkpoint=load)
    settings = integration.DeepSpeedRuntimeSettings(
        hot_swap=True, zero2=True, checkpoint_dir=tmp_path, checkpoint_interval=100,
        recovery_epoch=1, replica_timeout=3, hybrid_restore=True,
        inprocess_recovery=True, inprocess_replacement=True,
    )
    runtime = integration.DeepSpeedRecoveryRuntime(engine, settings)
    monkeypatch.setenv("MOEGAMBIT_GPU_LAYER_RESTORE", "1")
    monkeypatch.setenv("MOEGAMBIT_MODEL_KIND", "moe")
    monkeypatch.setenv("MOEGAMBIT_RECOVERY_FAILED_RANK", "2")
    monkeypatch.setenv("MOEGAMBIT_RECOVERY_FAILURE_STEP", "17")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    monkeypatch.setattr(layer_restore, "supports_layer_restore", lambda e: True)
    monkeypatch.setattr(layer_restore, "ExpertLayerRestore", CPUPlan)
    monkeypatch.setitem(sys.modules, "deepspeed.moe.ep_experts", SimpleNamespace(GroupedExperts=Experts))
    monkeypatch.setattr(checkpoint_commit, "resolve_committed_checkpoint", lambda path: "global_step10")
    monkeypatch.setattr(inprocess_recovery, "validate_replacement_process_groups", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "_report_rank_event", lambda *a, **kw: None)
    replica = SimpleNamespace(prepare=lambda: None, start=lambda step: None,
                              after_step=lambda step: None, before_step=lambda step: None,
                              wait_until_replicated=lambda step: None, close=lambda: None)
    monkeypatch.setattr(zero2, "DeepSpeedZero2Replica", lambda *a, **kw: replica)
    monkeypatch.setattr(hybrid_restore, "restore_non_expert_model_from_peer",
                        lambda e, **kw: setattr(e, "global_steps", 17))
    monkeypatch.setattr(hybrid_restore, "restore_non_expert_optimizer_from_peer", lambda *a, **kw: {})

    def gate(phase, metadata):
        history.append(phase)
        if phase == "expert_layers_ready":
            assert metadata == {"epoch": 1, "step": 17}
            assert all(torch.equal(p, q) for p, q in zip(model.parameters(), reference.parameters()))
            if failure == "gate":
                raise RuntimeError("gate failed")

    monkeypatch.setattr(inprocess_recovery, "wait_for_inprocess_recovery_gate", gate)
    runtime.start()
    assert runtime.step_transaction.committed_step == 17
    assert runtime.recovery_contract["local_deferred_layers"] == 3
    assert runtime._layer_restore._copies.queued == ["layers.0."]
    if failure == "epoch":
        runtime.current_recovery_epoch = 2
    if failure == "step":
        engine.global_steps += 1
    if failure:
        with pytest.raises(RuntimeError):
            engine._take_model_step()
        assert runtime.last_failure_decision.action is integration.FailureAction.CHECKPOINT_RESTART
        assert runtime.last_failure_decision.resume_step == 10
        with pytest.raises(RuntimeError, match="failed expert restore"):
            engine._take_model_step()
        assert "update" not in history
    else:
        engine._take_model_step()
        engine._take_model_step()
        assert history[-3:] == ["expert_layers_ready", "update", "update"]
        assert not runtime.recovery_contract["gpu_layer_fence_pending"]
        assert runtime.replica_stats()["pending_step"] == (19 if overlap else None)
    runtime.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA H2D")
def test_cuda_grouped_expert_equivalence():
    device = torch.device("cuda", torch.cuda.current_device())
    model, reference = Model(device), Model(device)
    state = {k: t.detach().cpu().pin_memory() for k, t in reference.state_dict().items()}
    plan = layer_restore.ExpertLayerRestore(model, device)
    with plan.capture(Optimizer(), Experts):
        model.load_state_dict(state)
    assert plan.count == 3
    plan.arm()
    check_update(model, reference, plan)


def test_aliased_destinations_cannot_change_after_capture():
    model = Model()
    plan = plan_for(model, Model().state_dict())
    model.layers[0].w1.data = model.layers[0].w1.detach().clone()
    with pytest.raises(RuntimeError, match="destination changed"):
        model(torch.rand(4, 4))
    plan.close()


def test_zero_configuration_guards(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    engine = SimpleNamespace(
        has_moe_layers=True, zero_optimization_stage=lambda: 1,
        zero_load_from_fp32_weights=lambda: True, zero_nvme_offload_optimizer=lambda: False,
        load_universal_checkpoint=lambda: False, optimizer=Optimizer(),
    )
    assert layer_restore.supports_layer_restore(engine)
    engine.zero_optimization_stage = lambda: 2
    assert layer_restore.supports_layer_restore(engine)
    engine.zero_load_from_fp32_weights = lambda: False
    assert not layer_restore.supports_layer_restore(engine)
    engine.zero_load_from_fp32_weights = lambda: True
    engine.zero_optimization_stage = lambda: 3
    assert not layer_restore.supports_layer_restore(engine)


def test_pageable_sources_load_eagerly():
    model, reference = Model(), Model()
    plan = layer_restore.ExpertLayerRestore(model, "cpu")
    with plan.capture(Optimizer(), Experts):
        model.load_state_dict(reference.state_dict())
    assert plan.count == 0
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), reference.parameters()))


def test_cuda_copy_protocol_on_fake_streams(monkeypatch):
    from contextlib import nullcontext

    actions = []
    producer = SimpleNamespace(
        wait_stream=lambda other: actions.append(("init", other)),
        record_event=lambda: "ready",
        synchronize=lambda: actions.append("finish"),
    )
    consumer = SimpleNamespace(wait_event=lambda event: actions.append(("wait", event)))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: producer)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: consumer)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    copies = layer_restore._CudaCopies("cuda:0")
    dst = SimpleNamespace(
        copy_=lambda src, non_blocking: actions.append((src, non_blocking)),
        record_stream=lambda stream: actions.append(("record", stream)),
    )
    event = copies.enqueue(SimpleNamespace(destinations=[dst], sources=["pinned"]))
    copies.wait(event)
    copies.finish()
    assert actions == [
        ("init", consumer), ("pinned", True), ("record", producer), ("wait", "ready"), "finish"
    ]


def test_survivor_waits_once_for_replacement(monkeypatch):
    calls = []
    engine = SimpleNamespace(global_steps=17, _take_model_step=lambda: calls.append("step"))
    settings = integration.DeepSpeedRuntimeSettings(
        hot_swap=True, zero2=False, checkpoint_dir=None, checkpoint_interval=0,
        recovery_epoch=1, replica_timeout=1, hybrid_restore=True, inprocess_recovery=True,
    )
    runtime = integration.DeepSpeedRecoveryRuntime(engine, settings)
    runtime._layer_fence = (1, 17)
    monkeypatch.setattr(inprocess_recovery, "wait_for_inprocess_recovery_gate",
                        lambda phase, metadata: calls.append((phase, metadata)))
    runtime._install_optimizer_step_hook()
    engine._take_model_step()
    engine._take_model_step()
    assert calls == [("expert_layers_ready", {"epoch": 1, "step": 17}), "step", "step"]
    runtime.close()
