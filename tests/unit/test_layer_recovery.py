"""Exercise real tensor serialization and the handoff to replacement workers."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def packed(tmp_path):
    from moegambit.adapters.deepspeed import packed_moe as mod

    mod.clear_cached_packed_experts()
    (tmp_path / "step1").mkdir()
    (tmp_path / "latest").write_text("step1")
    paths = []
    for layer in range(3):
        path = Path(mod.packed_expert_checkpoint_name(
            tmp_path, layer_id=layer, ep_rank=0, mp_rank=0, tag="step1"))
        state = mod.build_packed_expert_state(
            layer_id=layer, ep_rank=0, mp_rank=0, module_path=f"layers.{layer}",
            global_expert_start=0, num_local_experts=1,
            tensors={"w": torch.full((1, 4, 4), float(layer))})
        torch.save(state, path)
        paths.append(path)
    worker = mod.PackedExpertPrefetcher(
        tmp_path, mp_rank=0, ep_rank=0, expected_layers=3,
        max_bytes=1024**2, pin_memory=False, pipeline=True)
    yield mod, worker, paths
    worker.stop(timeout=3, discard=True)


def test_pipeline_reads_only_next_layer_while_pinning(packed, monkeypatch):
    mod, worker, paths = packed
    read_next = threading.Event()
    reads = []
    load = torch.load

    def observe(path, **kwargs):
        state = load(path, **kwargs)
        reads.append(path)
        if path == paths[1]:
            read_next.set()
        return state

    def pin(state):
        if state["layer_id"] == 0:
            assert read_next.wait(3)
            assert reads == paths[:2]
            assert not mod.has_cached_packed_expert(paths[0])
        return 0, None

    monkeypatch.setattr(torch, "load", observe)
    monkeypatch.setattr(mod, "_pin_packed_tensors", pin)
    worker.pin_memory = True
    worker._prefetch_tag("step1")
    assert worker.snapshot()["completed"]
    assert worker.snapshot()["bytes"] == 192
    for i, path in enumerate(paths):
        state = mod.take_cached_packed_expert(path)
        assert torch.all(state["expert_tensors"]["w"] == i)
        assert mod.take_cached_packed_expert(path) is None


def test_stop_discards_pending_read(packed, monkeypatch):
    mod, worker, paths = packed
    entered, resume = threading.Event(), threading.Event()
    load = torch.load

    def pause(path, **kwargs):
        if path == paths[1]:
            entered.set()
            assert resume.wait(5)
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", pause)
    worker.start()
    try:
        assert entered.wait(3)
        assert worker.stop(timeout=0, discard=True)["thread_alive"]
    finally:
        resume.set()
    assert not worker.stop(timeout=3)["thread_alive"]
    assert not any(map(mod.has_cached_packed_expert, paths))


def test_budget_prevents_speculative_load(packed, monkeypatch):
    mod, worker, paths = packed
    worker.max_bytes = paths[0].stat().st_size
    reads = []
    load = torch.load

    def observe(path, **kwargs):
        reads.append(path)
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", observe)
    worker._prefetch_tag("step1")
    assert reads == paths[:1]
    assert "budget exceeded" in worker.snapshot()["error"]
    assert worker.snapshot()["files"] == 1
    worker.max_bytes = 1024**2
    worker._prefetch_tag("step1")
    assert reads == paths and worker.snapshot()["completed"]


@pytest.mark.parametrize("pipeline", [False, True])
def test_replaced_layer_is_a_cache_miss(packed, pipeline):
    mod, worker, paths = packed
    worker.pipeline = pipeline
    worker._prefetch_tag("step1")
    paths[2].replace(paths[1])
    assert mod.take_cached_packed_expert(paths[0]) is not None
    assert mod.take_cached_packed_expert(paths[1]) is None
    assert mod.take_cached_packed_expert(paths[2]) is None


def test_corrupt_next_layer_never_publishes(packed):
    mod, worker, paths = packed
    paths[2].replace(paths[1])
    paths[2].write_bytes(paths[1].read_bytes())
    worker._prefetch_tag("step1")
    assert "layer_id mismatch" in worker.snapshot()["error"]
    assert worker.snapshot()["files"] == 1
    assert not any(map(mod.has_cached_packed_expert, paths[1:]))


@pytest.mark.parametrize("fault", [
    "duplicate", "missing_moment", "cold_missing_step", "bad_dtype", "bad_size", "missing_step", "bad_group", "shape", "missing_param", None,
])
def test_expert_restore_checks_last_shard_before_copy(monkeypatch, fault):
    from moegambit.adapters.megatron import elastic_client as client

    model = [torch.nn.Linear(2, 2, dtype=torch.bfloat16)]
    weights = list(model[0].parameters())
    masters = [torch.nn.Parameter(p.float().detach()) for p in weights]
    inner = torch.optim.AdamW(masters)
    for p, main in zip(weights, masters):
        p.allreduce = False
        main.grad = torch.ones_like(main)
    inner.step()
    wrapper = SimpleNamespace(optimizer=inner, float16_groups=[weights],
                              fp32_from_float16_groups=[masters])
    payload = dict(iteration=1, model=client._expert_model_sidecar_entries(model),
                   optimizer=client._expert_optimizer_sidecar_payload(
                       wrapper, client._build_model_param_name_map(model)))
    entries = payload["optimizer"]["entries"]
    if fault == "duplicate":
        entries.append(entries[-1])
    elif fault == "missing_moment":
        del entries[-1]["tensor_state"]["exp_avg_sq"]
    elif fault in ("missing_step", "cold_missing_step"):
        if fault == "cold_missing_step":
            inner.state.clear()
        del entries[-1]["tensor_state"]["step"]
    elif fault == "bad_dtype":
        entries[-1]["tensor_state"]["exp_avg"] = torch.zeros(2, dtype=torch.float64)
    elif fault == "bad_size":
        entries[-1]["tensor_state"]["exp_avg_sq"] = torch.zeros(3)
    elif fault == "bad_group":
        payload["optimizer"]["wrappers"][0]["param_groups"][0]["params"] = []
    elif fault == "shape":
        entries[-1]["main_param"] = torch.ones(3)
    elif fault == "missing_param":
        entries.pop()
    args = SimpleNamespace(iteration=0)
    monkeypatch.setenv("ELASTIC_CHECKPOINT_STEP", "1")
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: args))
    monkeypatch.setattr(client, "_load_expert_sidecar_into_cache", lambda **kw: (payload, {}))
    monkeypatch.setattr(client, "_EXPERT_SIDECAR_RESTORE_SUMMARY", {})
    tensors = weights + masters + [v for state in inner.state.values() for v in state.values()]
    before = [t.detach().clone() for t in tensors]
    with torch.no_grad():
        for tensor in tensors:
            tensor.fill_(19)
    if fault:
        with pytest.raises(RuntimeError, match="sidecar"):
            client.elastic_restore_expert_sidecar(model, wrapper)
        assert all(torch.all(t == 19) for t in tensors)
        assert args.iteration == 0
        assert client._EXPERT_SIDECAR_RESTORE_SUMMARY is None
    else:
        client.elastic_restore_expert_sidecar(model, wrapper)
        assert all(torch.equal(t, expected) for t, expected in zip(tensors, before))
        assert args.iteration == 1
        reference = [torch.nn.Parameter(t.detach().clone()) for t in masters]
        expected_optimizer = torch.optim.AdamW(reference)
        for p, entry in zip(reference, entries):
            p.grad = torch.full_like(p, 0.25)
            expected_optimizer.state[p] = {k: v.clone() for k, v in entry["tensor_state"].items()}
        for p in masters:
            p.grad = torch.full_like(p, 0.25)
        expected_optimizer.step()
        inner.step()
        for actual, expected in zip(masters, reference):
            assert torch.equal(actual, expected)
            for key, value in expected_optimizer.state[expected].items():
                assert torch.equal(inner.state[actual][key], value)
