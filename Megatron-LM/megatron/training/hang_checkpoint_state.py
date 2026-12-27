"""Completed-step state shared by emergency capture and healthy conversion."""

import copy
import random

import numpy as np
import torch


def get_train_state():
    from . import global_vars
    return getattr(global_vars, 'get_train_state', lambda: None)()


def local_rng_state():
    state = {
        'random_rng_state': random.getstate(),
        'np_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': None,
        'rng_tracker_states': {},
    }
    if torch.cuda.is_available():
        from megatron.core import tensor_parallel

        state['cuda_rng_state'] = torch.cuda.get_rng_state()
        state['rng_tracker_states'] = tensor_parallel.get_cuda_rng_tracker().get_states()
    return state


def restore_rng(state):
    random.setstate(state['random_rng_state'])
    np.random.set_state(state['np_rng_state'])
    torch.set_rng_state(state['torch_rng_state'].cpu())
    if state['cuda_rng_state'] is not None:
        from megatron.core import tensor_parallel

        torch.cuda.set_rng_state(state['cuda_rng_state'].cpu())
        tensor_parallel.get_cuda_rng_tracker().set_states(
            {key: value.cpu() for key, value in state['rng_tracker_states'].items()}
        )


def model_state(models, include_extra=True):
    buffers, extra = {}, {}
    for chunk, model in enumerate(models):
        for name, module in model.named_modules():
            key = f'{chunk}.{name}'
            for buffer_name, buffer in module._buffers.items():
                if buffer is not None and buffer_name not in module._non_persistent_buffers_set:
                    buffers[f'{key}.{buffer_name}'] = buffer
            if (
                include_extra
                and type(module).get_extra_state is not torch.nn.Module.get_extra_state
            ):
                extra[key] = module.get_extra_state()
    return buffers, extra


def capture(models, previous=None):
    """Copy only persistent model state; never clone model parameters."""
    from torch.utils._pytree import tree_map

    buffers, extra = model_state(models)
    previous = previous or {}
    backups = {}
    for name, value in buffers.items():
        backup = previous.get('buffers', {}).get(name)
        if (
            backup is None
            or backup.shape != value.shape
            or backup.dtype != value.dtype
            or backup.device != value.device
        ):
            backup = torch.empty_like(value)
        backup.copy_(value.detach())
        backups[name] = backup
    clone = lambda value: (
        value.detach().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
    )

    native = get_train_state()
    return {
        'buffers': backups,
        'extra': tree_map(clone, extra),
        'rng': tree_map(clone, local_rng_state()),
        'train_state': tree_map(clone, native.state_dict()) if native is not None else None,
    }


def restore_model(models, saved):

    if saved.get("train_state") is not None:
        native = get_train_state()
        if native is None:
            raise ValueError("Native TrainState is not initialized")
        native.load_state_dict(saved["train_state"])
    buffers, _ = model_state(models, include_extra=False)
    if buffers.keys() != saved['buffers'].keys():
        raise ValueError('Persistent model buffer layout changed')
    with torch.no_grad():
        for name, value in buffers.items():
            source = saved['buffers'][name]
            if source.shape != value.shape or source.dtype != value.dtype:
                raise ValueError(f'Persistent buffer shape/dtype changed: {name}')
            value.copy_(source)
    expected_extra = {
        f'{chunk}.{name}'
        for chunk, model in enumerate(models)
        for name, module in model.named_modules()
        if type(module).get_extra_state is not torch.nn.Module.get_extra_state
    }
    if expected_extra != saved['extra'].keys():
        raise ValueError('Model extra-state layout changed')
    for chunk, model in enumerate(models):
        for name, module in model.named_modules():
            key = f'{chunk}.{name}'
            if key in saved['extra']:
                module.set_extra_state(saved['extra'][key])
