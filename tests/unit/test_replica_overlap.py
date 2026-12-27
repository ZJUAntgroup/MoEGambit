"""Ordering and failure semantics of the DeepSpeed replica fence."""

from types import SimpleNamespace

import pytest

from moegambit.adapters.deepspeed import checkpoint_commit
from moegambit.adapters.deepspeed.integration import (
    DeepSpeedRecoveryRuntime, DeepSpeedRuntimeSettings,
)
from moegambit.core.step_transaction import FailureAction, StepPhase


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.setenv("MOEGAMBIT_ZERO2_REPLICA_OVERLAP", "1")
    calls = []

    def update():
        engine.global_steps += 1
        calls.append(("update", engine.global_steps))

    def save(*args, **kwargs):
        calls.append(("save", engine.global_steps))
        return "saved"

    engine = SimpleNamespace(global_steps=0, _take_model_step=update, save_checkpoint=save)
    settings = DeepSpeedRuntimeSettings(
        hot_swap=True, zero2=False, hybrid_restore=True,
        checkpoint_dir=tmp_path, checkpoint_interval=3,
        recovery_epoch=1, replica_timeout=1.0, inprocess_recovery=True,
    )
    runtime = DeepSpeedRecoveryRuntime(engine, settings)
    runtime.zero2 = SimpleNamespace(
        before_step=lambda step: calls.append(("before", step)),
        after_step=lambda step: calls.append(("send", step)),
        wait_until_replicated=lambda step: calls.append(("ack", step)),
        close=lambda: calls.append(("close", engine.global_steps)),
    )
    runtime.step_transaction.mark_optimizer_snapshot(0)
    monkeypatch.setattr(runtime, "_report_rank_event", lambda *a, **kw: None)
    monkeypatch.setattr(checkpoint_commit, "publish_checkpoint",
                        lambda *args: calls.append(("publish", engine.global_steps)))
    runtime._install_optimizer_step_hook()
    return runtime, calls


def test_overlap_only_until_next_mutation(pair):
    runtime, calls = pair
    step = runtime.engine._take_model_step
    step()
    runtime.record_training_phase(StepPhase.FORWARD)
    runtime.record_training_phase(StepPhase.BACKWARD)
    assert calls == [("before", 0), ("update", 1), ("send", 1)]
    assert runtime.step_transaction.optimizer_snapshot_step == 0
    step()
    assert calls[-3:] == [("ack", 1), ("update", 2), ("send", 2)]
    assert runtime.replica_stats()["pending_step"] == 2
    assert runtime.step_transaction.optimizer_snapshot_step == 1
    step()
    assert calls[-6:] == [
        ("ack", 2), ("update", 3), ("send", 3), ("ack", 3), ("save", 3), ("publish", 3)
    ]
    assert runtime.step_transaction.checkpoint_step == 3
    assert runtime.replica_stats()["confirmed_updates"] == 3
    assert runtime.replica_stats()["pending_step"] is None
    runtime.close()


@pytest.mark.parametrize("boundary", ["save", "close", "injection", "flush"])
def test_drain_before_publication_or_handoff(pair, boundary):
    runtime, calls = pair
    runtime.engine._take_model_step()
    if boundary == "save":
        assert runtime.engine.save_checkpoint("manual") == "saved"
        assert calls[-2:] == [("ack", 1), ("save", 1)]
    elif boundary == "injection":
        runtime.wait_for_failure_commit(1)
    elif boundary == "flush":
        runtime.record_training_phase(StepPhase.FORWARD)
        runtime.flush_replica(1)
        assert runtime.step_transaction.phase is StepPhase.FORWARD
    runtime.close()
    assert calls[-1] == ("close", 1)
    assert calls.count(("ack", 1)) == 1
    assert runtime.step_transaction.optimizer_snapshot_step == 1


@pytest.mark.parametrize("fault", ["send", "epoch", "step", "timeout", "forward", "close"])
def test_unconfirmed_snapshot_fails_closed(pair, fault):
    runtime, calls = pair

    def fail(step):
        raise TimeoutError("unavailable")

    if fault == "send":
        runtime.zero2.after_step = fail
        with pytest.raises(TimeoutError):
            runtime.engine._take_model_step()
    else:
        runtime.engine._take_model_step()
        runtime.record_training_phase(StepPhase.FORWARD)
        if fault == "forward":
            runtime.record_training_failure(RuntimeError("forward"))
        else:
            if fault == "epoch":
                runtime.current_recovery_epoch += 1
            elif fault == "step":
                runtime.engine.global_steps += 1
            else:
                runtime.zero2.wait_until_replicated = fail
            with pytest.raises((TimeoutError, RuntimeError)):
                if fault == "close":
                    runtime.close()
                else:
                    runtime.engine._take_model_step()
    assert runtime.last_failure_decision.action is FailureAction.CHECKPOINT_RESTART
    assert runtime.replica_stats()["aborted"]
    assert runtime.step_transaction.optimizer_snapshot_step == 0
    if fault != "close":
        runtime.close()
    assert calls[-1][0] == "close"
    with pytest.raises(RuntimeError, match="restart required"):
        runtime.engine._take_model_step()
    with pytest.raises(RuntimeError, match="restart required"):
        runtime.engine.save_checkpoint("manual")
    assert [v for k, v in calls if k == "update"] == [1]
    assert not any(k == "save" for k, _ in calls)


@pytest.mark.parametrize("mismatch", ["missing_group", "newer_version"])
def test_check_every_namespace_before_update(pair, mismatch):
    from moegambit.adapters.deepspeed.zero2 import DeepSpeedZero2Error, DeepSpeedZero2Replica

    runtime, calls = pair
    runtime.engine._take_model_step()
    replica = DeepSpeedZero2Replica(SimpleNamespace(optimizer=None))
    runtime.zero2 = replica
    replica._group_indices = {"dense": (0,), "expert": (1,)}
    replica.managers["dense"] = SimpleNamespace(
        wait_until_replicated=lambda step: None, local_replicated_step=1,
    )
    if mismatch == "newer_version":
        replica.managers["expert"] = SimpleNamespace(
            wait_until_replicated=lambda step: None, local_replicated_step=2,
        )
    with pytest.raises(DeepSpeedZero2Error):
        runtime.engine._take_model_step()
    assert runtime.last_failure_decision.action is FailureAction.CHECKPOINT_RESTART
    assert ("update", 2) not in calls
