"""Local CPU or device staging callback for an already isolated Megatron owner."""

from ...errors import StateUnavailable
from ...state.catalog import StateSourceKind


def keeper_loader(*, root, restart, token, rank, generation, boundary, world_size,
                  layout, extract=None, timeout=120, memory=False, remap=None,
                  selective=True, stats=None):
    """Use remap=(driver, device) only from the replacement main thread.

    Register a unique locator per rank and recovery epoch on its original host.

    extract(payload, entries) projects native optimizer shards onto the validated
    adapter catalog. It must not touch live optimizer objects or launch CUDA work.
    Only use trusted job-private storage, as native checkpoints contain pickle.
    """
    boundary = dict(boundary)

    def validate(payload):
        expected = dict(format="megatron-native-emergency-v1", world_size=world_size,
                        rank=rank, generation=generation, boundary=boundary, layout=layout)
        if any(payload.get(k) != v for k, v in expected.items()):
            raise StateUnavailable("native keeper layout or owner mismatch")
        if payload.get("boundary_state") is None or any(
            leaf.get("state") is None for leaf in payload["optimizers"]
        ):
            raise StateUnavailable("incomplete keeper state")

    def read(entries):
        import torch
        from vmm_checkpoint.control import request_rank

        if not entries or any(
            s.kind is not StateSourceKind.LOCAL
            or s.version.committed_step != boundary["iteration"]
            or s.metadata.get("generation") != generation
            or s.metadata.get("rank") != rank
            for s in entries.values()
        ):
            raise StateUnavailable("source does not match local keeper")
        if remap is not None:
            from vmm_checkpoint.remap import request_remap
            driver, device = remap
            deferred = set()

            def project(metadata):
                validate(metadata)
                return native_adam_extract(metadata, entries, deferred_bf16=deferred)

            select = selective and extract is None
            with torch.cuda.device(device):
                payload = request_remap(root, restart, token, rank=rank, generation=generation,
                                        boundary=boundary, driver=driver, device=device, timeout=timeout,
                                        project=project if select else None, stats=stats)
                if select:
                    for key in deferred:
                        payload[key] = payload[key].bfloat16()
                    return payload
        else:
            with request_rank(root, restart, token, rank=rank, generation=generation,
                              boundary=boundary, timeout=timeout, memory=memory) as stream:
                payload = torch.load(stream, map_location="cpu", weights_only=False)
        validate(payload)
        return (extract or native_adam_extract)(payload, entries)

    read.main_thread = remap is not None
    return read


def native_adam_extract(payload, entries, *, deferred_bf16=None):
    """Map FP32 and BF16 Adam state using native param-group IDs, never zip by ID."""
    import math
    values = {}
    try:
        layout = payload["layout"]
        chunks = {d[0].split(".", 1)[0] for _, _, groups in layout
                  for group in groups for d in group}
        for (_, kind, groups), leaf in zip(layout, payload["optimizers"], strict=True):
            if kind not in ("Adam", "AdamW", "FusedAdam"):
                raise StateUnavailable("unsupported optimizer")
            state = leaf["state"]
            for specs, weights, group in zip(groups, leaf["weights"], state["param_groups"], strict=True):
                for spec, master, index in zip(specs, weights, group["params"], strict=True):
                    raw, shape, dtype, interval, master_shape = spec
                    chunk, name = raw.split(".", 1)
                    if len(chunks) > 1 or chunk != "0":
                        name = f"chunk{chunk}/{name}"
                    master_dtype = str(master.dtype)
                    if deferred_bf16 is not None:
                        master_dtype = "torch." + master_dtype.removeprefix("torch.")
                    if dtype not in ("torch.float32", "torch.bfloat16") or master_dtype != "torch.float32":
                        raise StateUnavailable("unsupported master or model dtype")
                    if interval is not None:
                        start, end = interval
                        if not 0 <= start < end <= math.prod(shape) or math.prod(master_shape) != end-start:
                            raise StateUnavailable("invalid optimizer slice")
                        name += f"@{start}:{end}"
                    elif tuple(master_shape) != tuple(shape):
                        raise StateUnavailable("full parameter shape mismatch")
                    key = f"parameter/{name}"
                    prefix = f"optimizer/{name}/"
                    if key in values or tuple(master.shape) != tuple(master_shape):
                        raise StateUnavailable("duplicate shard or master shape mismatch")
                    values[prefix + "fp32_master"] = master
                    values[key] = master
                    if dtype == "torch.bfloat16" and key in entries:
                        if deferred_bf16 is None:
                            values[key] = master.bfloat16()
                        else:
                            deferred_bf16.add(key)
                    slots = state["state"][index]
                    for slot in ("exp_avg", "exp_avg_sq"):
                        if tuple(slots[slot].shape) != tuple(master_shape) or slots[slot].dtype != master.dtype:
                            raise StateUnavailable("Adam moment shape mismatch")
                    if "step" not in slots and "step" in group:
                        values[prefix + "step"] = group["step"]
                    for slot, value in slots.items():
                        values[prefix + slot] = value
        return {key: values[key] for key in entries}
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise StateUnavailable("invalid native Adam state or missing identity") from exc
