import pytest

from moegambit.adapters.deepspeed.inprocess_recovery import _warmup_rounds
from moegambit.adapters.deepspeed import hybrid_restore as hr
from moegambit.capabilities import AdapterCapabilities
from moegambit.policy.base import RecoveryFacts
from moegambit.policy.multisource import MultiSourcePolicy, RecoveryCosts
from moegambit.policy.transfer import Route
from moegambit.runtime.multisource import Bundle
from moegambit.runtime.recovery_plan import RecoveryMode
from moegambit.state.catalog import StateSource, StateSourceKind as K
from moegambit.state.version import StateVersion


def test_rounds_preserve_local_order():
    groups = [('dp', (0, 1)), ('dp', (2, 3)), ('tp', (0, 2)), ('tp', (1, 3))]
    assert _warmup_rounds(groups) == [groups[:2], groups[2:]]
    assert _warmup_rounds(groups[:1] * 2) == [groups[:1], groups[:1]]


def test_local_pair(monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(hr, "_inprocess_recovery_active", lambda: True)
    monkeypatch.setenv("MOEGAMBIT_LOCAL_PAIRS", "1")
    calls = []
    monkeypatch.setattr(dist, "new_group", lambda **kw: calls.append(kw))
    for rank in (0, 1, 2):
        monkeypatch.setattr(dist, "get_rank", lambda: rank)
        hr._new_restore_group([2, 0])
    assert calls == [dict(ranks=[0, 2], backend="nccl", use_local_synchronization=True)] * 2


@pytest.mark.parametrize("step_us,mode", [(1, RecoveryMode.CHECKPOINT), (20, RecoveryMode.PEER)])
def test_restart_includes_replay(step_us, mode):
    version = StateVersion(10)
    meta = dict(placement="unique", tags=["expert"])
    saved = StateSource(K.CHECKPOINT, StateVersion(5), "file", meta)
    local = StateSource(K.LOCAL, version, "vmm", meta)
    facts = RecoveryFacts((1,), 10, 5, dict(a=(local, saved)), (),
                          AdapterCapabilities(peer_parameter_restore=True))
    policy = MultiSourcePolicy(lambda f: (version, [Bundle(("a",), True)]),
                               measure=lambda k, s: Route("gpu", 10, 40),
                               costs=lambda f: RecoveryCosts(5, 10, step_us))
    decision = policy.decide(facts)
    assert decision.mode is mode
    assert decision.evidence["restart_with_replay_us"] == 10 + 5 * step_us
    assert policy.select(facts, decision)["a"] == (local if mode is RecoveryMode.PEER else saved)


def test_protocol_two_digest():
    manifest, digest = hr._optimizer_manifest_for_refs([])
    entry = dict(namespace="dense", owner_rank=0, holder_rank=1, step=3,
                 replica_ring_ranks=[0, 1], manifest=manifest, manifest_hash="sha256:" + digest)
    hr._validate_optimizer_peer_entry(entry, plan=hr.OptimizerPeerRestorePlan("dense", 0, 1, (0, 1)),
                                      expected_step=3, local_manifest=manifest, local_manifest_hash=digest)


def test_pair_cache_scoped_to_handoff(monkeypatch):
    monkeypatch.setattr(hr, "_new_restore_group", lambda ranks: object())
    plan = hr.OptimizerPeerRestorePlan("dense", 0, 1, (0, 1))
    cache = {}
    first = hr._restore_pair(plan, cache)
    assert hr._restore_pair(plan, cache) is first
    assert hr._restore_pair(plan, {}) is not first
