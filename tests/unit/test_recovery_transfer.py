"""Guard the transport optimizations independently of CUDA availability."""
from types import SimpleNamespace as NS

import pytest

from moegambit.adapters import generic_ddp as ddp
from moegambit.adapters.megatron.parallel_state_hooks import MegatronParallelStateHooks


def options(monkeypatch):
    adapter = ddp.GenericDDPStateAdapter()
    adapter._context.batch_peer_options = True
    results = {}
    refs = [
        NS(identity=key, kind=ddp.StateKind.OPTIMIZER_SCALAR, tensor=None,
           scalar_get=lambda v=value: v, scalar_set=lambda v, k=key: results.update({k: v}))
        for key, value in (("lr", 0.003), ("betas", (0.9, 0.99)), ("amsgrad", False))
    ]
    source = ddp.StateSource(ddp.StateSourceKind.PEER, ddp.StateVersion(4), "rank://0")
    sources = ddp.StateSources({r.identity: source for r in refs})
    monkeypatch.setattr(ddp, "_require_torch", lambda: NS(distributed=NS(get_rank=lambda: 0)))
    return adapter, refs, sources, results


def test_option_batch_order_and_receiver(monkeypatch):
    adapter, refs, sources, results = options(monkeypatch)
    frames = []

    def send(payload, **kwargs):
        frames.append(payload)
        return payload

    monkeypatch.setattr(adapter, "_broadcast_bytes", send)
    assert adapter._peer_options(refs, sources) == {"lr", "betas", "amsgrad"}
    assert len(frames) == 1
    results.clear()
    monkeypatch.setattr(ddp, "_require_torch", lambda: NS(distributed=NS(get_rank=lambda: 1)))
    monkeypatch.setattr(adapter, "_broadcast_bytes", lambda payload, **kw: frames[0])
    adapter._peer_options(refs[::-1], sources)
    assert results == {"lr": 0.003, "betas": (0.9, 0.99), "amsgrad": False}
    results.clear()
    frames[0] = frames[0][:-1]
    with pytest.raises(ddp.StateUnavailable):
        adapter._peer_options(refs, sources)
    assert not results


def test_bounded_option_fallback(monkeypatch):
    adapter, refs, sources, results = options(monkeypatch)
    monkeypatch.setattr(ddp, "_MAX_SERIALIZED_SCALAR_BYTES", 40)
    monkeypatch.setattr(adapter, "_broadcast_bytes", lambda payload, **kw: payload)
    assert adapter._peer_options(refs, sources) == set()
    assert not results


@pytest.mark.parametrize("failure", ["missing", "duplicate", "invalid_rank", "changed_member", "swapped_order"])
def test_group_preflight_before_detach(monkeypatch, failure):
    monkeypatch.setenv("ELASTIC_SELECTIVE_GROUP_REBUILD", "1")
    dist = NS(is_initialized=lambda: True, get_world_size=lambda: 4,
              GroupMember=NS(NON_GROUP_MEMBER=-1), get_backend=lambda group: "nccl")
    torch = NS(cuda=NS(synchronize=lambda: None), distributed=dist)
    hooks = MegatronParallelStateHooks()
    for g in (1, 1 if failure == "duplicate" else 2):
        hooks._record(("pair", (0, 1), "nccl", False), "nccl", "pair", False, g)
    detached = []

    def snapshot(torch_module, group):
        if group == 2:
            if failure == "changed_member":
                return {"group": group, "pg_group_ranks": {0: 0, 3: 1}}
            if failure == "swapped_order":
                return {"group": group, "pg_group_ranks": {0: 1, 1: 0}}
            raise RuntimeError("missing registration")
        return {"group": group, "pg_group_ranks": {0: 0, 1: 1}}

    monkeypatch.setattr(hooks, "_snapshot_registered_group", snapshot)
    monkeypatch.setattr(hooks, "_detach_registered_group", lambda t, s: detached.append(s))
    with pytest.raises(RuntimeError, match={"changed_member":"membership", "swapped_order":"membership",
                                          "missing":"missing registration",
                                          "duplicate":"duplicate", "invalid_rank":"replacement rank"}[failure]):
        hooks.prepare_selective_rebuild(4 if failure == "invalid_rank" else 3, torch_module=torch)
    assert not detached and len(hooks.group_specs) == 2
    assert not hooks.selective_rebuild_active


def test_report_requires_exact_pairing_and_warmup_exclusion(tmp_path):
    import json
    import runpy
    from pathlib import Path
    report = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                                "examples/recovery_compare/report.py"))["report"]
    with pytest.raises(ValueError, match="PASSED"):
        report(tmp_path)
    (tmp_path/"PASSED").touch()
    config = dict(modes=["restart", "uninterrupted"], repeats=1, backend="gloo",
                  torch="test", failed=1, save=3, fault=4, end=5)
    (tmp_path/"config.json").write_text(json.dumps(config))
    trial = dict(repetition=1, warmup=False, digest="ok", first_commit_s=.02,
                 recovery_replay_s=.01, window_s=.5, replay_steps=1)
    path = tmp_path/"trials.jsonl"
    path.write_text(json.dumps(dict(trial, mode="restart"))+"\n")
    with pytest.raises(ValueError, match="unpaired"):
        report(tmp_path)
    with path.open("a") as out:
        print(json.dumps(dict(trial, mode="uninterrupted", replay_steps=0)), file=out)
        print(json.dumps(dict(trial, mode="restart", repetition=0, warmup=True, window_s=9)), file=out)
    assert "| restart | 1 | 10.00 | 20.00 | 500.00 |" in report(tmp_path)
    with path.open("a") as out:
        print(json.dumps(dict(trial, mode="restart")), file=out)
    with pytest.raises(ValueError, match="duplicate"):
        report(tmp_path)
