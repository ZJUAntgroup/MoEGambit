from types import SimpleNamespace
import pytest

from moegambit.errors import RecoveryRejected, StateUnavailable
from moegambit.runtime.multisource import Bundle, StagingResolver, plan_bundles, stage
from moegambit.state.catalog import StateSource, StateSourceKind as K
from moegambit.state.version import StateVersion
from vmm_checkpoint.keeper import State, rank_directory


def test_only_complete_experts_can_be_stale():
    now, old = StateVersion(350), StateVersion(200)
    peer = StateSource(K.PEER, now, "peer")
    keeper = StateSource(K.LOCAL, now, "keeper")
    saved = StateSource(K.CHECKPOINT, old, "ckpt")
    groups = [Bundle(("router",)), Bundle(("a", "am"), True), Bundle(("b", "bm"), True)]
    inventory = dict(router=[peer], a=[keeper], am=[keeper], b=[peer, saved], bm=[saved])
    with pytest.raises(RecoveryRejected):
        plan_bundles(groups, inventory, now)
    seen = []
    result = plan_bundles(groups, inventory, now, admit=lambda pairs: seen.append(pairs) is None)
    assert seen == [(("b", old), ("bm", old))]
    assert result == dict(router=peer, a=keeper, am=keeper, b=saved, bm=saved)
    for change in (dict(router=[saved]), dict(bm=[]), dict(am=[saved])):
        with pytest.raises(RecoveryRejected):
            plan_bundles(groups, dict(inventory, **change), now, admit=lambda _: True)
    inventory["bm"] = [peer]
    assert plan_bundles(groups, inventory, now)["b"] == peer


def test_read_once_per_locator_and_no_partial_result():
    source = StateSource(K.LOCAL, StateVersion(1), "rank")
    plan = SimpleNamespace(state_sources=dict(a=source, b=source))
    calls = []

    def read(entries):
        calls.append(set(entries))
        return {"a": 1}

    with stage(StagingResolver({"rank": read}).resolve(plan)) as finish:
        with pytest.raises(StateUnavailable):
            finish()
    assert calls == [{"a", "b"}]


def test_keeper_requires_dead_owner_exact_boundary_and_generation(tmp_path):
    state = State(None)
    state.config = dict(rank=2, generation="g")
    boundary = dict(iteration=9, consumed_train_samples=32)
    state.commit(dict(boundary=boundary, references=[]))
    req = dict(rank=2, generation="g", boundary=boundary)
    assert rank_directory(state, lambda: False, req, tmp_path) == tmp_path / "local/2"
    with pytest.raises(RuntimeError):
        rank_directory(state, lambda: True, req, tmp_path)
    for change in (dict(rank=3), dict(generation="old"), dict(boundary=dict(iteration=9))):
        with pytest.raises(ValueError):
            rank_directory(state, lambda: False, dict(req, **change), tmp_path)
    state.invalidate()
    with pytest.raises(RuntimeError):
        rank_directory(state, lambda: False, req, tmp_path)


def test_coordinator_preserves_selection_and_binds_risk_to_missing_experts():
    from moegambit.capabilities import AdapterCapabilities
    from moegambit.control.service import RecoveryCoordinatorService
    from moegambit.policy.base import RecoveryFacts
    from moegambit.policy.multisource import MultiSourcePolicy
    from moegambit.runtime.recovery_plan import RecoveryMode

    now, old = StateVersion(10), StateVersion(5)
    meta = dict(placement="unique", tags=["expert"])
    saved = StateSource(K.CHECKPOINT, old, "file", meta)
    local = StateSource(K.LOCAL, now, "vmm", meta)
    seen = []

    def evaluate(facts):
        seen.append(facts.quality_context["stale_identities"])
        raise ValueError("unavailable")

    policy = MultiSourcePolicy(
        lambda f: (now, [Bundle(("a",), True), Bundle(("b",), True)]),
        provider=SimpleNamespace(evaluate=evaluate), mode="enforce",
    )
    service = RecoveryCoordinatorService(policy=policy, store_provider=lambda _: {})
    assert service.source_planner is policy
    sources = dict(a=(local, saved), b=(saved,))
    caps = AdapterCapabilities(peer_parameter_restore=True, moe_state_classification=True)
    facts = RecoveryFacts((1,), 10, 5, sources, (), caps)
    decision = policy.decide(facts)
    assert seen == [["b"]]
    assert decision.mode is RecoveryMode.CHECKPOINT
    assert policy.select(facts, decision) == dict(a=saved, b=saved)
    sources["b"] = (saved, local)
    decision = policy.decide(facts)
    assert decision.mode is RecoveryMode.PEER
    assert policy.select(facts, decision) == dict(a=local, b=local)
    assert seen == [["b"]]


def test_local_export_does_not_wait_for_survivors(tmp_path, monkeypatch):
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from vmm_checkpoint import control, keeper

    # Substitute only CUDA materialization, serialization, and Linux peer credentials.
    monkeypatch.setattr(keeper, "peer_pid", lambda sock: 1)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(save=lambda p, w: w.write(b"state")))
    boundary = dict(iteration=7)
    owner = keeper.Keeper.__new__(keeper.Keeper)
    owner.control = control
    owner.state = State(None)
    owner.state.config = dict(rank=0, size=8, root=str(tmp_path), restart=0, generation="run")
    owner.state.commit(dict(boundary=boundary, references=[]))
    owner.state.snapshot = lambda alive, boundary: {}
    owner.alive = lambda: False
    prefix = "/tmp/mg-" + control.hashlib.sha256(str(tmp_path).encode()).hexdigest()[:18]
    monkeypatch.setattr(control, "socket_prefix", lambda *_: prefix)
    path = tmp_path.__class__(prefix + "0-vmm-1.sock")
    owner.notice = owner.listen(path)
    owner.notice.settimeout(4)

    def serve():
        owner.save(owner.accept_notice())

    try:
        with ThreadPoolExecutor(1) as pool:
            run = pool.submit(serve)
            with control.request_rank(tmp_path, 0, "epoch", rank=0, generation="run",
                                      boundary=boundary, timeout=4) as stream:
                assert stream.read() == b"state"
            run.result()
        assert not (tmp_path / "restart_0/epoch/finished.json").exists()
        assert not (tmp_path / "restart_0/epoch/agreed.json").exists()
    finally:
        owner.notice.close()
        path.unlink(missing_ok=True)


@pytest.mark.parametrize("fail", [False, True])
def test_double_buffer_overlaps_host_copy_and_frees_both_slots(fail):
    from threading import Event, get_ident
    from vmm_checkpoint.driver import Driver
    from vmm_checkpoint.protocol import TensorRef

    driver = Driver.__new__(Driver)
    driver.pipeline = True
    driver.BATCH_REFS = 1
    main = get_ident()
    started, second = Event(), Event()
    freed = []

    def transfer(ptrs, spans, offsets, count, size, host):
        assert get_ident() == main
        host._obj.value = ptrs[0]
        if ptrs[0] == 200:
            assert started.wait(3)
            second.set()
        return 0

    def clone(address, ref):
        if address == 100:
            started.set()
            assert second.wait(3)
            if fail:
                raise ValueError("copy failed")
        return address

    driver.read_batch = transfer
    driver.clone_host = clone
    driver.lib = SimpleNamespace(vmm_free_host=lambda p: freed.append(p.value))
    refs = [TensorRef(i, 0, 4, "float32", (1,), (1,)) for i in (1, 2)]
    allocations = {1: (100,), 2: (200,)}
    if fail:
        with pytest.raises(ValueError, match="copy failed"):
            driver.read_many(allocations, refs)
    else:
        assert driver.read_many(allocations, refs) == dict(zip(refs, (100, 200)))
    assert freed == [100, 200]
    assert driver.pinned_staging_peak_bytes == 8


def test_route_requires_isolation_and_commit():
    from moegambit.detection.diagnosis import recovery_route
    samples = [dict(rank=i, status="process_exited", alert=True) for i in range(2)]
    opts = dict(healthy_devices={0}, keeper_ranks={0, 1})
    assert recovery_route(samples, 2, isolated=set(), committed=True, **opts)[0] == "request_isolation"
    assert recovery_route(samples, 2, isolated={0, 1}, committed=False, **opts) == ("restart", ())
    assert recovery_route(samples, 2, isolated={0, 1}, committed=True, **opts) == ("plan", (0,))


def test_native_adam_uses_serialized_ids():
    from moegambit.adapters.megatron.keeper import native_adam_extract
    spec = ("0.a", (2,), "torch.float32", None, (2,))
    tensor = SimpleNamespace(shape=(2,), dtype="torch.float32")
    slots = dict(exp_avg=tensor, exp_avg_sq=tensor, step=9)
    state = dict(param_groups=[dict(params=[42])], state={42: slots})
    data = dict(layout=[("wrapper", "AdamW", [[spec]])],
                optimizers=[dict(weights=[[tensor]], state=state)])
    assert native_adam_extract(data, ["optimizer/a/step"]) == {"optimizer/a/step": 9}
    del slots["exp_avg"]
    with pytest.raises(StateUnavailable):
        native_adam_extract(data, ["parameter/a"])


@pytest.mark.parametrize("corrupt", [True, False])
def test_memory_descriptor_roundtrip(corrupt):
    import socket
    import hashlib
    import tempfile
    import time
    from vmm_checkpoint.control import receive_memory

    left, right = socket.socketpair()
    with left, right, tempfile.TemporaryFile() as stream:
        stream.write(b"state")
        stream.seek(0)
        digest = hashlib.sha256(b"bad" if corrupt else b"state").hexdigest()
        socket.send_fds(left, [f"5 {digest}".encode()], [stream.fileno()])
        if corrupt:
            with pytest.raises(ValueError, match="digest"):
                receive_memory(right, 0, time.monotonic() + 2)
        else:
            with receive_memory(right, 0, time.monotonic() + 2) as fd:
                assert fd.read() == b"state"


def test_keeper_memory_sender(monkeypatch):
    import os
    import socket
    import sys
    import tempfile
    import time
    from vmm_checkpoint import control, keeper

    with tempfile.TemporaryFile() as tmp:
        monkeypatch.setattr(os, "memfd_create", lambda *_: os.dup(tmp.fileno()), raising=False)
        monkeypatch.setattr(os, "MFD_CLOEXEC", 1, raising=False)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(save=lambda p, w: w.write(b"state")))
        owner = keeper.Keeper.__new__(keeper.Keeper)
        owner.control = control
        owner.state = SimpleNamespace(snapshot=lambda *_: {})
        owner.alive = lambda: False
        left, right = socket.socketpair()
        with left, right:
            owner.send_memory(left, dict(timeout=2, boundary={"iteration": 9}, generation="test"))
            with control.receive_memory(right, 0, time.monotonic() + 2) as fd:
                assert fd.read() == b"state"
            assert owner.closing
