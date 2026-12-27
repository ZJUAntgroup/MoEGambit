from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from moegambit.adapters.deepspeed.zero2 import zero_replica_loader
from moegambit.errors import StateUnavailable
from moegambit.replication import (
    OptimizerTensorRef, OptimizerScalarRef, capture_optimizer_snapshot,
    memory_replica_sources,
)
from moegambit.runtime.multisource import StagingResolver, stage


def replica():
    tensors = [OptimizerTensorRef("master", torch.arange(4.).view(2, 2), False),
               OptimizerTensorRef("bf16", torch.ones(4, dtype=torch.bfloat16), True),
               OptimizerTensorRef("moment", torch.tensor([5., 9.]), False)]
    scalars = [OptimizerScalarRef("step", {"step": 6}, "step", False)]
    snapshot = capture_optimizer_snapshot(owner_rank=2, holder_rank=5, generation=8,
                                          step=6, tensor_refs=tensors, scalar_refs=scalars)
    snapshot.segments = snapshot.wire_header()["segments"]
    sources = memory_replica_sources(snapshot, recovery_epoch=9)
    loader = zero_replica_loader(snapshot=snapshot, version=sources["step"].version,
                                 owner=2, holder=5, generation=8,
                                 tensor_refs=tensors, scalar_refs=scalars)
    return snapshot, sources, loader


def resolve(sources, loader):
    return StagingResolver({s.locator: loader for s in sources.values()}).resolve(
        SimpleNamespace(state_sources=sources))


def test_selective_read_one_check_per_snapshot(monkeypatch):
    from moegambit.replication import optimizer_memory
    snapshot, sources, loader = replica()
    calls = []
    original = optimizer_memory._validate_snapshot

    def validate(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(optimizer_memory, "_validate_snapshot", validate)
    del sources["master"]
    with stage(resolve(sources, loader)) as finish:
        values = finish().by_identity
    assert calls == [1]
    assert values.keys() == sources.keys() and values["step"] == 6
    assert values["bf16"].dtype == torch.bfloat16
    assert values["moment"].tolist() == [5., 9.]
    assert values["moment"].untyped_storage().nbytes() == 8
    values["moment"].zero_()
    assert snapshot.buffers["torch.float32"][-2:].tolist() == [5., 9.]


@pytest.mark.parametrize("fault", ["unused_corrupt", "alias", "epoch", "missing_counter",
                                   "holder", "generation", "manifest", "owner"])
def test_no_partial_result_on_invalid_replica(fault):
    snapshot, sources, loader = replica()
    source = sources["moment"]
    if fault == "unused_corrupt":
        snapshot.buffers["torch.bfloat16"].zero_()
    elif fault == "alias":
        source = replace(source, locator=sources["master"].locator)
    elif fault == "epoch":
        source = replace(source, version=replace(source.version, recovery_epoch=10))
    elif fault == "missing_counter":
        snapshot.scalars.clear()
    elif fault == "holder":
        snapshot.holder_rank += 1
    elif fault == "generation":
        snapshot.generation += 1
    elif fault == "manifest":
        source = replace(source, metadata={"manifest_hash": "different"})
    else:
        source = replace(source, metadata={"owner": 3})
    with stage(resolve({"moment": source}, loader)) as finish:
        with pytest.raises(StateUnavailable, match="staging failed"):
            finish()


def test_first_failure_wins_over_blocked_sibling():
    _, sources, _ = replica()
    blocked, release, stopped = Event(), Event(), Event()

    def load(entries):
        if "master" in entries:
            blocked.set()
            try:
                release.wait(10)
                return {"master": 1}
            finally:
                stopped.set()
        assert blocked.wait(2)
        return {}

    try:
        # The same generic loader must retain independent per-locator reads.
        pending = resolve({k: sources[k] for k in ("master", "moment")}, load)
        with stage(pending, timeout=2) as finish:
            with pytest.raises(StateUnavailable, match="missing staged state for moment"):
                finish()
            assert not stopped.is_set()
    finally:
        release.set()
    assert stopped.wait(2)


@pytest.mark.parametrize("exported", [True, False])
def test_interrupted_slot_overwrite_never_exposes_torn_snapshot(exported):
    import socket
    from moegambit.replication import Zero2MemoryReplicaManager
    from moegambit.replication.transport import send_json

    previous, _, _ = replica()
    manager = Zero2MemoryReplicaManager(
        rank=5, buffer_slots=1, tensor_refs_fn=list, scalar_refs_fn=list,
        publish_endpoint_fn=None, wait_endpoint_fn=None)
    manager.owner_to_receive = 2
    manager.generation = 8
    manager._peer_slots[0] = previous
    manager._peer_committed_step = 6
    if exported:
        held = manager.get_peer_snapshot(2, 6)
    sender, receiver = socket.socketpair()
    with sender, receiver:
        receiver.settimeout(2)
        manager._incoming = receiver
        header = previous.wire_header()
        header["step"] = 7
        send_json(sender, header, limits=manager.limits)
        sender.sendall(b"bad!")
        sender.shutdown(socket.SHUT_WR)
        manager._receiver_loop()
    with pytest.raises(RuntimeError, match="unavailable"):
        manager.get_peer_snapshot(2, 7)
    if exported:
        assert manager.get_peer_snapshot(2, 6) is held
        assert held.buffers["torch.float32"].tolist() == [0., 1., 2., 3., 5., 9.]
    else:
        with pytest.raises(RuntimeError, match="unavailable"):
            manager.get_peer_snapshot(2, 6)
