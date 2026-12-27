"""Publish completed-step state to an independent exportable-VMM keeper.

Normal steps retain auxiliary state and publish CPU metadata, never parameter copies.
Only the keeper reads GPU state, after training exit. Healthy conversion reuses
native optimizer loading and model parameter gathering.
"""

import copy
import logging
import os
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)
_saver = None
_restored_state = None
_restored_args = None
PROGRESS = (
    'iteration',
    'consumed_train_samples',
    'skipped_train_samples',
    'consumed_valid_samples',
    'num_floating_point_operations_so_far',
)
LAYOUT = (
    'tensor_model_parallel_size',
    'pipeline_model_parallel_size',
    'context_parallel_size',
    'expert_model_parallel_size',
    'expert_tensor_parallel_size',
    'virtual_pipeline_model_parallel_size',
    'num_layers',
    'hidden_size',
    'ffn_hidden_size',
    'num_attention_heads',
    'num_query_groups',
    'num_experts',
    'num_moe_experts',
    'padded_vocab_size',
)


def _layout_config(config, group_query_attention=None):
    """Match native argument/config query-group semantics without changing args.

    Without GQA, the native builder ignores the CLI's num_query_groups value
    and uses one KV group per head. FLOPs accounting fills that args field
    later in training; healthy conversion validates before that mutation.
    """
    config = dict(config)
    if 'num_query_groups' in config and (
        group_query_attention is False or config['num_query_groups'] is None
    ):
        config['num_query_groups'] = config.get('num_attention_heads')
    return config


def optimizer_leaves(optimizer):
    children = getattr(optimizer, 'chained_optimizers', None)
    if children is not None:
        for child in children:
            yield from optimizer_leaves(child)
    elif optimizer is not None and not getattr(optimizer, 'is_stub_optimizer', False):
        yield optimizer


def collect(models, optimizer):
    """Find stable FP32 owners and frozen weights without copying parameters."""
    import torch

    named = {}
    for chunk, model in enumerate(models):
        for name, param in model.named_parameters():
            named.setdefault(id(param), (f'{chunk}.{name}', param))
    managed, leaves, layouts = set(), list(optimizer_leaves(optimizer)), []
    for field in ('dp_cp_params_list', 'expt_dp_params_list'):
        for params in getattr(optimizer, field, None) or ():
            managed.update(id(param) for param in params)
    for leaf in leaves:
        aliases = {}
        for params, masters in zip(
            getattr(leaf, 'float16_groups', ()), getattr(leaf, 'fp32_from_float16_groups', ())
        ):
            aliases.update((id(master), (param, None)) for param, master in zip(params, masters))
        distributed = hasattr(leaf, 'model_param_group_index_map')
        indices = {}
        if distributed:
            for buffer in leaf.buffers:
                managed.update(id(param) for param in buffer.params)
            for param, index in leaf.model_param_group_index_map.items():
                interval = leaf._get_model_param_range_map(param)['param']
                indices[index] = (param, [interval.start, interval.end])
        groups = []
        for group_index, group in enumerate(leaf.optimizer.param_groups):
            descriptors = []
            for index, master in enumerate(group['params']):
                param, interval = (
                    indices[(group_index, index)]
                    if distributed
                    else aliases.get(id(master), (master, None))
                )
                if (
                    master.dtype != torch.float32
                    or hasattr(master, '_quantizer')
                    or hasattr(master, '_fp8_dtype')
                ):
                    raise ValueError('Emergency checkpoint requires ordinary FP32 main parameters')
                name, _ = named[id(param)]
                managed.add(id(param))
                descriptors.append(
                    (name, tuple(param.shape), str(param.dtype), interval, tuple(master.shape))
                )
            groups.append(descriptors)
        layouts.append((type(leaf).__name__, type(leaf.optimizer).__name__, groups))
    extra, frozen = {}, {}
    # Frozen values are read only after notice. Reject storage that training may overwrite.
    mutable_storage = {
        param.untyped_storage()._cdata for _, param in named.values() if param.requires_grad
    }
    for model in models:
        mutable_storage.update(buffer.untyped_storage()._cdata for buffer in model.buffers())
    for leaf in leaves:
        for buffer in getattr(leaf, 'buffers', ()):
            for field in ('grad_data', 'param_data'):
                tensor = getattr(buffer, field, None)
                if tensor is not None:
                    mutable_storage.add(tensor.untyped_storage()._cdata)
    for identity, (name, param) in named.items():
        if identity in managed:
            continue
        if not param.requires_grad:
            if (
                type(param) not in (torch.Tensor, torch.nn.Parameter)
                or param.dtype not in (torch.float32, torch.bfloat16, torch.float16)
                or any(hasattr(param, key) for key in ('_quantizer', '_fp8_dtype'))
                or param.device.type not in ('cpu', 'cuda')
                or (param.numel() and not param.untyped_storage().nbytes())
                or param.untyped_storage()._cdata in mutable_storage
            ):
                raise ValueError(f'No stable readable frozen weight for {name}')
        if param.dtype == torch.float32 and not any(
            hasattr(param, key) for key in ('_quantizer', '_fp8_dtype')
        ):
            extra[name] = param.detach()
        elif not param.requires_grad:
            frozen[name] = param.detach()
        else:
            raise ValueError(f'No FP32 owner/source for {name}')
    return leaves, layouts, extra, frozen


def snapshot_tree(value, transform):
    # Standard PyTorch container traversal; no sharded-state/factory reimplementation.
    import torch
    from torch.utils._pytree import tree_map

    return tree_map(
        lambda item: transform(item) if isinstance(item, torch.Tensor) else copy.deepcopy(item),
        value,
    )


def validate_config(args, recovering=False):
    for name in (
        'use_precision_aware_optimizer',
        'optimizer_cpu_offload',
        'use_custom_fsdp',
        'use_torch_fsdp2',
        'use_megatron_fsdp',
        'external_cuda_graph',
        'use_legacy_models',
        'moe_use_upcycling',
    ):
        if getattr(args, name, False):
            raise ValueError(f'FP32 emergency checkpoint does not support {name}')
    if getattr(args, "cuda_graph_impl", "none") != "none":
        raise ValueError("Emergency checkpoint does not support CUDA graphs")
    if getattr(args, "gtp_weight_remat_world_size", 1) != 1:
        raise ValueError("Emergency checkpoint requires one weight-rematerialization rank")
    if getattr(args, 'rerun_mode', 'disabled') != 'disabled':
        raise ValueError('Use disabled reruns')
    if getattr(args, "dataloader_type", None) not in (None, "single", "cyclic"):
        raise ValueError("Emergency checkpoint supports native single/cyclic dataloaders only")


class Saver:
    """Publish native state; only the independent VMM keeper can write GPU data."""

    def __init__(self, root, args, models, optimizer, scheduler, rank, size, device):
        from vmm_checkpoint.client import current

        self.args, self.models = args, models
        self.optimizer, self.scheduler = optimizer, scheduler
        self.rank, self.size, self.device = rank, size, device
        # setup() runs after native checkpoint loading. A complete resume
        # already has initialized optimizer state; it need not update again
        # before protecting its first completed-step boundary.
        self.initialized = bool(
            (getattr(args, 'iteration', 0) or 0) > 0
            and (getattr(args, 'load', None) or getattr(args, 'load_hang_checkpoint', None))
            and not getattr(args, 'no_load_optim', False)
            and not getattr(args, 'finetune', False)
        )
        self.updating = False
        self.boundary = self.boundary_state = self.ready = None
        self.client = current()
        # Auxiliary writer streams are not covered by a default-stream event.
        if getattr(args, 'overlap_param_gather_with_optimizer_step', False):
            raise ValueError('VMM checkpoint does not support optimizer-step overlap')
        for leaf in optimizer_leaves(optimizer):
            if type(leaf.optimizer).__name__ not in (
                'Adam',
                'AdamW',
                'SGD',
                'FusedAdam',
                'FusedSGD',
            ):
                raise ValueError('VMM checkpoint requires a supported current-stream optimizer')
        self.client.bind(root, rank, size, int(os.getenv('TORCHELASTIC_RESTART_COUNT', '0')))

    @contextmanager
    def step(self, iteration, consumed, skipped, valid, flops):
        import torch

        # ACK before overwriting the previous auxiliary backup, even after skips.
        self.client.invalidate()
        self.updating = False
        self.boundary = dict(zip(PROGRESS, (iteration, consumed, skipped, valid, flops)))
        if self.initialized:
            from . import hang_checkpoint_state

            self.boundary_state = hang_checkpoint_state.capture(self.models, self.boundary_state)
            self.boundary_state['args'] = snapshot_tree(
                vars(self.args), lambda value: value.detach().clone()
            )
            payload = self.payload()
            if self.ready is None:
                self.ready = torch.cuda.Event()
            self.ready.record(torch.cuda.current_stream(self.device))
            # A different process cannot infer completion from our stream. Wait
            # only this event before publishing SAFE, never the entire device.
            self.ready.synchronize()
            self.client.publish(payload)
        try:
            yield
        except BaseException:
            # Python exceptions may unwind/free published tensors. SIGKILL never
            # executes this path; its already imported SAFE state remains usable.
            self.client.invalidate()
            raise

    def begin_update(self):
        # Synchronous ACK is necessary: a queued/asynchronous invalidation could
        # arrive after optimizer writes or after the training process is killed.
        self.client.invalidate()
        self.updating = True

    def payload(self):
        leaves, layout, extra, frozen = collect(self.models, self.optimizer)
        return {
            'format': 'megatron-native-emergency-v1',
            'rank': self.rank,
            'world_size': self.size,
            'checkpoint_version': 3.1,
            'args': dict((self.boundary_state or {}).get('args', vars(self.args)), **self.boundary),
            'boundary_state': self.boundary_state,
            'config': {name: getattr(self.args, name, None) for name in LAYOUT},
            'boundary': self.boundary,
            'layout': layout,
            'model_frozen': frozen,
            'model_fp32': extra,
            'optimizers': [
                {
                    'weights': [
                        [p.detach() for p in group['params']]
                        for group in leaf.optimizer.param_groups
                    ],
                    'state': None if self.args.no_save_optim else leaf.optimizer.state_dict(),
                    'scaler': (
                        leaf.grad_scaler.state_dict()
                        if not self.args.no_save_optim and getattr(leaf, 'grad_scaler', None)
                        else None
                    ),
                }
                for leaf in leaves
            ],
            'scheduler': (
                self.scheduler.state_dict()
                if self.scheduler is not None and not self.args.no_save_optim
                else None
            ),
        }

    def close(self):
        self.client.invalidate()


def setup(args, models, optimizer, scheduler):
    global _saver
    root = os.getenv('MEGATRON_HANG_CHECKPOINT_DIR')
    if root:
        import torch

        from megatron.core.utils import unwrap_model

        validate_config(args)
        _saver = Saver(
            root,
            args,
            unwrap_model(models),
            optimizer,
            scheduler,
            torch.distributed.get_rank(),
            torch.distributed.get_world_size(),
            torch.cuda.current_device(),
        )


@contextmanager
def step(*progress):
    if _saver is None:
        yield
    else:
        with _saver.step(*progress):
            yield


def begin_update():
    if _saver is not None:
        _saver.begin_update()


def updated(success):
    if _saver is not None:
        _saver.initialized |= bool(success)


def close():
    global _saver
    if _saver is not None:
        _saver.close()
        _saver = None


def _require_same_layout(saved, current, path):
    """Fail before loading tensors and identify the first incompatible metadata field."""
    if saved == current:
        return
    if isinstance(saved, dict) and isinstance(current, dict) and saved.keys() == current.keys():
        for key in current:
            _require_same_layout(saved[key], current[key], f'{path}.{key}')
    elif (
        isinstance(saved, (list, tuple))
        and type(saved) is type(current)
        and len(saved) == len(current)
    ):
        for index, (left, right) in enumerate(zip(saved, current)):
            _require_same_layout(left, right, f'{path}[{index}]')
    raise ValueError(
        f'Recovery layout mismatch at {path}: saved={repr(saved)[:200]}, '
        f'current={repr(current)[:200]}'
    )


def restore(directory, args, models, optimizer, scheduler):
    """HEALTHY launch only: native FP32 state loading and model BF16 gathering.

    Initialize the original model/optimizer, then restore this complete emergency
    state directly. The ordinary writer converts it without another checkpoint.
    """
    global _restored_state, _restored_args
    import torch

    from megatron.core.utils import unwrap_model

    from vmm_checkpoint import control

    validate_config(args, recovering=True)
    directory, rank, size = (
        Path(directory),
        torch.distributed.get_rank(),
        torch.distributed.get_world_size(),
    )
    models = unwrap_model(models)

    def agree(error):
        errors = [None] * size
        torch.distributed.all_gather_object(errors, error)
        if any(errors):
            raise ValueError(f'FP32 checkpoint recovery failed: {errors}')

    error = None
    try:
        manifest = control.complete_manifest(
            directory, expected_generation=os.environ.get('MEGATRON_VMM_SOURCE_GENERATION')
        )
        with (directory / f'rank_{rank}.pt').open('rb') as stream:
            control.verify_shard(stream, manifest, rank)
            payload = torch.load(stream, map_location='cpu', weights_only=False)
        leaves, layout, extra, frozen = collect(models, optimizer)
        checks = (
            ('format', payload['format'], 'megatron-native-emergency-v1'),
            ('generation', payload.get('generation'), manifest.get('generation')),
            ('rank', payload['rank'], rank),
            ('world_size', payload['world_size'], size),
            ('manifest.world_size', manifest['world_size'], size),
            ('boundary', payload['boundary'], manifest['boundary']),
            ('layout', payload['layout'], layout),
            (
                'config',
                _layout_config(
                    payload['config'], payload.get('args', {}).get('group_query_attention')
                ),
                _layout_config(
                    {name: getattr(args, name, None) for name in LAYOUT},
                    getattr(args, 'group_query_attention', None),
                ),
            ),
            ('model_frozen.keys', payload['model_frozen'].keys(), frozen.keys()),
            ('model_fp32.keys', payload['model_fp32'].keys(), extra.keys()),
            ('optimizer_count', len(payload['optimizers']), len(leaves)),
        )
        for name, saved, current in checks:
            _require_same_layout(saved, current, name)
        if payload.get('boundary_state') is None:
            raise ValueError('Recovery layout mismatch: missing boundary_state')
    except Exception as exc:
        error = str(exc)
    agree(error)
    error = None
    try:
        with torch.no_grad():
            for leaf, saved in zip(leaves, payload['optimizers']):
                if len(saved['weights']) != len(leaf.optimizer.param_groups):
                    raise ValueError('FP32 parameter group count mismatch')
                if saved['state'] is not None and not getattr(args, 'no_load_optim', False):
                    leaf.optimizer.load_state_dict(saved['state'])
                for group, weights in zip(leaf.optimizer.param_groups, saved['weights']):
                    if len(group['params']) != len(weights):
                        raise ValueError('FP32 parameter group size mismatch')
                    for param, value in zip(group['params'], weights):
                        if param.shape != value.shape or value.dtype != torch.float32:
                            raise ValueError('Invalid FP32 weight shape/dtype')
                        param.copy_(value)
                if saved['scaler'] is not None and not getattr(args, 'no_load_optim', False):
                    leaf.grad_scaler.load_state_dict(saved['scaler'])
            for name, param in extra.items():
                value = payload['model_fp32'][name]
                if value.shape != param.shape or value.dtype != torch.float32:
                    raise ValueError('Invalid additional FP32 parameter')
                param.copy_(value)
            for name, param in frozen.items():
                value = payload['model_frozen'][name]
                if value.shape != param.shape or value.dtype != param.dtype:
                    raise ValueError(f'Invalid frozen weight shape/dtype: {name}')
                param.copy_(value)
        if payload['scheduler'] is not None and not getattr(args, 'no_load_optim', False):
            # The native loader increments this counter; restoration must be absolute.
            scheduler.num_steps = 0
            scheduler.load_state_dict(payload['scheduler'])
    except Exception as exc:
        error = str(exc)
    agree(error)
    # This release owns staging, quantization, shared buffers and synchronous gathering.
    optimizer.quantize_and_sync_model_params_from_main_params()
    for name, value in payload['boundary'].items():
        setattr(args, name, value)
    from . import hang_checkpoint_state

    state = payload['boundary_state']
    error = None
    try:
        hang_checkpoint_state.restore_model(models, state)
        hang_checkpoint_state.restore_rng(state['rng'])
    except Exception as exc:
        error = str(exc)
    agree(error)
    # The model and trainer now own their state. Only RNG needs a second restore.
    _restored_state = {'rng': state['rng']}
    _restored_args = payload.get('args')


def restore_rng_after_setup():
    """Iterator construction/warmup may consume RNG after optimizer restoration."""
    if _restored_state is not None:
        from . import hang_checkpoint_state

        hang_checkpoint_state.restore_rng(_restored_state['rng'])


def checkpoint_args(current):
    """Retain full source configuration when using the ordinary conversion writer."""
    if _restored_args is None or not (
        getattr(current, 'ckpt_convert_format', None)
        or getattr(current, 'hang_checkpoint_conversion', False)
    ):
        return current
    result = copy.copy(current)
    vars(result).update(_restored_args)
    return result
