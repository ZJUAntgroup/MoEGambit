import os
import socket
import tempfile
import pickle
from types import SimpleNamespace as NS
import pytest

from moegambit.adapters.megatron.keeper import native_adam_extract
from moegambit.control.supervisor import recover_once
from moegambit.errors import StateUnavailable
from moegambit.runtime.recovery_plan import RecoveryMode
from vmm_checkpoint.remap import publish, receive
from vmm_checkpoint.protocol import TensorRef


def test_remap_fd_lifetime():
    left, right = socket.socketpair()
    req = dict(generation="g", rank=3, boundary=dict(iteration=15))
    released = []
    ref = TensorRef(1, 0, 4, "float32", (1,), (1,))
    import io
    class Encoder(pickle.Pickler):
        def persistent_id(self, obj):
            return ("vmm", ref) if obj is marker else None
    marker = object()
    output = io.BytesIO()
    Encoder(output).dump(dict(req, tensor=marker))
    manifest = dict(boundary=req["boundary"], references={ref}, blob=output.getvalue())
    with left, right, tempfile.TemporaryFile() as file:
        file.write(b"abcd")
        file.flush()
        state = NS(manifest=manifest, handles={1: file.fileno()}, allocations={1:(100,4,1)},
                   safe_boundary=lambda _: req["boundary"])
        publish(left, state, lambda: False, req)
        driver = NS(import_fd=lambda fd,n,d: os.pread(fd,n,0), release=released.append,
                    copy_device=lambda allocation,r,d: allocation)
        assert receive(right, req, driver, 0)["tensor"] == b"abcd"
        assert released == [b"abcd"]


def test_bf16_slice():
    master = NS(shape=(3,), dtype="torch.float32", bfloat16=lambda: "bf16")
    spec = ("0.w", (6,), "torch.bfloat16", [3,6], (3,))
    state = dict(param_groups=[dict(params=[7], step=10)],
                 state={7:dict(exp_avg=master, exp_avg_sq=master)})
    data = dict(layout=[("dist", "AdamW", [[spec]])],
                optimizers=[dict(weights=[[master]], state=state)])
    entries = {"parameter/w@3:6":"bf16", "optimizer/w@3:6/step":10,
               "optimizer/w@3:6/fp32_master":master}
    assert native_adam_extract(data, entries) == entries
    with pytest.raises(StateUnavailable):
        native_adam_extract(data, ["parameter/w"])


@pytest.mark.parametrize("commit", [True, False])
def test_supervisor(commit):
    plan = NS(failed_ranks=(1,), mode=RecoveryMode.PEER, resume_step=10, state_sources={})
    seen = []
    site = NS(isolate=lambda ranks:ranks, freeze_survivors=lambda _:True,
              healthy_devices=lambda:[1], keeper_ranks=lambda:[1],
              prepare=lambda ranks, local: NS(plan=plan, local=local),
              launch_replacements=lambda a:a.local == (1,),
              rebuild_survivors=lambda a:seen.append("rebuild"),
              await_commit=lambda a,t:commit and t==11, restart=lambda reason:"restart")
    samples = [dict(rank=0, status="ok", alert=False),
               dict(rank=1, status="process_exited", alert=True)]
    assert recover_once(samples, 2, site) == ("committed" if commit else "restart")
    assert seen == ["rebuild"]


def test_missing_zero_namespace_does_not_apply(monkeypatch):
    from moegambit.adapters.deepspeed import zero2
    replica = object.__new__(zero2.DeepSpeedZero2Replica)
    def missing(*args):
        raise RuntimeError("missing")
    replica.managers = dict(a=NS(get_peer_snapshot=lambda r,s:NS(owner_rank=r,step=s)),
                            b=NS(get_peer_snapshot=missing))
    replica._group_indices = dict(a=(0,), b=(1,))
    replica._tensor_refs = replica._scalar_refs = lambda _: []
    monkeypatch.setattr(zero2, "apply_optimizer_snapshot", lambda *a, **kw:pytest.fail())
    with pytest.raises(RuntimeError, match="missing"):
        replica.restore_local_snapshot(1, 10)


def test_batch_drains_before_cleanup_even_on_error(monkeypatch):
    import sys
    from vmm_checkpoint.driver import Driver
    driver = Driver.__new__(Driver)
    driver.lib = NS(vmm_enqueue_device=lambda *a: 0)
    calls = []
    stream = NS(synchronize=lambda: calls.append("drained"))
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(current_stream=lambda d: stream)))
    monkeypatch.setenv("MEGATRON_VMM_BATCH_D2D", "1")
    with pytest.raises(ValueError):
        with driver.device_batch(0):
            assert driver._batch[0] is stream
            raise ValueError("bad tensor")
    assert driver._batch is None
    assert calls == ["drained"]


@pytest.mark.parametrize("mode", ["full", "selective", "wrong_layout", "missing_slot", "copy_error", "cpu_only"])
def test_adam_loader_imports_only_selected_segments(monkeypatch, mode):
    """Use real FD passing and manifest decoding, with host bytes standing in for a CUDA allocation."""
    import io
    import sys
    from contextlib import nullcontext
    from moegambit.adapters.megatron.keeper import keeper_loader
    from moegambit.state.catalog import StateSource, StateSourceKind
    from moegambit.state.version import StateVersion
    from vmm_checkpoint import remap

    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(device=lambda _: nullcontext())))
    req = dict(generation="g", rank=0, boundary=dict(iteration=15))
    specs = [(f"0.{name}", (2,), "torch.bfloat16", [0, 1], (1,)) for name in ("a", "b")]
    layout = [("dist", "AdamW", [specs])]
    refs = [TensorRef(i, off, 4, "float32", (1,), (1,))
            for i in (1, 2) for off in (0, 4, 8)]
    slots = {i:dict(exp_avg=refs[3*i+1], exp_avg_sq=refs[3*i+2], step=15) for i in (0, 1)}
    if mode == "missing_slot":
        del slots[0]["exp_avg"]
    opt = dict(weights=[[refs[0], refs[3]]],
               state=dict(param_groups=[dict(params=[0, 1])], state=slots))
    payload = dict(req, layout=layout, optimizers=[opt], world_size=1, boundary_state={},
                   format="megatron-native-emergency-v1")

    class Encoder(pickle.Pickler):
        def persistent_id(self, obj):
            # Do not recursively pickle a TensorRef as its own persistent ID.
            if any(obj is ref for ref in refs):
                return ("vmm", TensorRef(**vars(obj)))
            return None

    buf = io.BytesIO()
    Encoder(buf).dump(payload)
    manifest = dict(boundary=req["boundary"], references=set(refs), blob=buf.getvalue())
    released, imported, stats = [], [], {}

    def copy(allocation, ref, device):
        if mode == "copy_error":
            raise RuntimeError("transfer failed")
        data = allocation[ref.offset:ref.offset + ref.span]
        return NS(dtype="torch.float32", shape=(1,), data=data, bfloat16=lambda: data[:2])

    def load(fd, n, device):
        imported.append(os.pread(fd, n, 0))
        return imported[-1]

    driver = NS(import_fd=load, release=released.append, copy_device=copy)
    left, right = socket.socketpair()
    with left, right, tempfile.TemporaryFile() as a, tempfile.TemporaryFile() as b:
        for f, data in [(a, b"aaaa11112222"), (b, b"bbbb33334444")]:
            f.write(data)
            f.flush()
        state = NS(manifest=manifest, handles={1:a.fileno(), 2:b.fileno()},
                   allocations={i:(100,12,1) for i in (1,2)}, safe_boundary=lambda _:req["boundary"])
        publish(left, state, lambda:False, req)

        def request(*args, **kwargs):
            return receive(right, req, driver, 0, project=kwargs["project"], stats=kwargs["stats"])

        monkeypatch.setattr(remap, "request_remap", request)
        loader = keeper_loader(root=".", restart=0, token="test", world_size=1, stats=stats,
                               layout=[] if mode == "wrong_layout" else layout, remap=(driver, 0),
                               selective=mode != "full", **req)
        source = StateSource(StateSourceKind.LOCAL, StateVersion(15), metadata=req)
        keys = ["optimizer/a@0:1/step"]
        if mode != "cpu_only":
            keys += ["optimizer/a@0:1/fp32_master", "parameter/a@0:1", "optimizer/a@0:1/exp_avg"]
        entries = dict.fromkeys(keys, source)
        if mode in ("wrong_layout", "missing_slot"):
            with pytest.raises(StateUnavailable):
                loader(entries)
            assert not imported
            return
        if mode == "copy_error":
            with pytest.raises(RuntimeError, match="transfer failed"):
                loader(entries)
            assert len(imported) == 1 and released == imported
            return
        result = loader(entries)
        assert released == imported
        assert result[keys[0]] == 15
        assert result.keys() == entries.keys()
        if mode == "cpu_only":
            assert not imported and stats["copied_bytes"] == stats["mapped_bytes"] == 0
            return
        assert result[keys[1]].data == b"aaaa"
        assert result[keys[2]] == b"aa"
        assert result[keys[3]].data == b"1111"
        assert stats["mapped_bytes"] == (24 if mode == "full" else 12)
        assert stats["copied_bytes"] == (24 if mode == "full" else 8)
        assert stats["copied_tensors"] == (6 if mode == "full" else 2)


@pytest.mark.parametrize("other", ["process_stopped", "process_completed"])
def test_mixed_failure_never_freezes_unavailable_survivor(other):
    samples = [dict(rank=0, status=other, alert=True),
               dict(rank=1, status="process_exited", alert=True)]
    assert recover_once(samples, 2, NS()) == "investigate"


@pytest.mark.parametrize("reason", ["healthy", "device_lost", "keeper_lost", "not_eligible",
                                    "wrong_owner", "wrong_version", "missing_generation"])
def test_supervisor_rechecks_planned_keeper_before_launch(reason):
    from moegambit.state.catalog import StateSource, StateSourceKind
    from moegambit.state.version import StateVersion
    samples = [dict(rank=0, status="progress_stall", alert=True),
               dict(rank=1, status="process_exited", alert=True)]
    generation = "" if reason == "missing_generation" else "g"
    owner = 0 if reason == "wrong_owner" else 1
    src = StateSource(StateSourceKind.LOCAL, StateVersion(9 if reason == "wrong_version" else 10),
                      "keeper", dict(rank=owner, generation=generation))
    plan = NS(failed_ranks=(1,), mode=RecoveryMode.PEER, resume_step=10, state_sources={"w":src})
    devices = iter([[] if reason == "not_eligible" else [1], [] if reason == "device_lost" else [1]])
    keepers = iter([[1], [] if reason == "keeper_lost" else [1]])
    called = []
    site = NS(isolate=iter, freeze_survivors=lambda _:True, healthy_devices=lambda:next(devices),
              keeper_ranks=lambda:next(keepers), prepare=lambda *_:NS(plan=plan),
              launch_replacements=lambda _:called.append("launch") is None,
              rebuild_survivors=lambda _:called.append("rebuild"),
              await_commit=lambda a,t:t == 11, restart=lambda reason:reason)
    result = recover_once(samples, 2, site)
    if reason == "healthy":
        assert result == "committed" and sorted(called) == ["launch", "rebuild"]
    else:
        assert result in ("ineligible local recovery source", "local device or keeper lost during planning")
        assert not called


def test_zero_invalid_second_manifest_prevents_first_write(monkeypatch):
    from moegambit.adapters.deepspeed import zero2
    replica = object.__new__(zero2.DeepSpeedZero2Replica)
    replica._group_indices = dict(a=(0,), b=(1,))
    replica.managers = {key: NS(get_peer_snapshot=lambda r, s: NS(owner_rank=r, step=s))
                        for key in replica._group_indices}
    replica._tensor_refs = replica._scalar_refs = lambda indices: indices
    writes = []

    def apply(snapshot, tensors, scalars, *, restore_expert, validate_only=False):
        if tensors == (1,):
            raise RuntimeError("manifest mismatch")
        if not validate_only:
            writes.append(tensors)

    monkeypatch.setattr(zero2, "apply_optimizer_snapshot", apply)
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        replica.restore_local_snapshot(1, 10)
    assert not writes
