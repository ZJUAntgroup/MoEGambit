"""Coordinator-side opt-in policy. Use the same instance as source_planner."""

from dataclasses import dataclass, replace
from typing import Mapping

from ..errors import RecoveryRejected
from ..runtime.multisource import propose_bundles
from ..runtime.recovery_plan import RecoveryMode
from ..state.catalog import StateSource, StateSourceKind as K
from .transfer import balance
from .base import PolicyDecision, checkpoint_version
from .moe_hybrid import _classification
from .quality_risk import QualityRiskPolicy
from .resolver import DeterministicStateSourcePlanner, serialize_source_candidates


@dataclass(frozen=True, kw_only=True)
class _Selected(PolicyDecision):
    selected: Mapping[str, StateSource]


class MultiSourcePolicy(QualityRiskPolicy):
    """inventory(facts) supplies the verified commit and complete adapter groups."""

    def __init__(self, inventory, *, measure=None, **kwargs):
        super().__init__(**kwargs)
        self.inventory = inventory
        self.measure = measure

    def decide(self, facts):
        checkpoint = checkpoint_version(facts)
        evidence = self._policy_evidence()
        classes = _classification(facts)
        caps = facts.capabilities
        if not classes or not caps.peer_parameter_restore:
            return self._fallback(checkpoint, "missing placement or peer support",
                                  evidence, "unsupported_inventory")
        try:
            committed, groups = self.inventory(facts)
            groups = tuple(groups)
            if committed.committed_step != facts.resume_step:
                raise RecoveryRejected("commit mismatch")
            for group in groups:
                if group.routed_expert and not all(
                    k in classes and classes[k][1] for k in group.identities
                ):
                    raise RecoveryRejected("non-expert in expert group")
            sources = {
                key: tuple(s for s in options if (
                    s.kind in (K.PEER, K.LOCAL)
                    or (s.kind is K.MEMORY_REPLICA and caps.optimizer_memory_replication)
                    or (s.kind is K.CHECKPOINT and s.version == checkpoint
                        and checkpoint.committed_step < facts.resume_step)
                ))
                for key, options in facts.available_state_sources.items()
            }
            # Build a tentative plan only. No descriptor leaves the coordinator
            # until the inherited calibrated policy approves the actual mixture.
            selected, mask = propose_bundles(groups, sources, committed)
        except RecoveryRejected as exc:
            return self._fallback(checkpoint, str(exc), evidence, "invalid_bundle")
        if self.measure is not None:
            selected, estimates = balance(selected, sources, self.measure)
            evidence.update(estimates)
        stale = [key for key, _ in mask]
        if not stale:
            return _Selected(RecoveryMode.PEER, "all bundles exact", evidence, selected=selected)
        if not caps.moe_state_classification or checkpoint is None:
            return self._fallback(checkpoint, "missing hybrid capability or fallback",
                                  evidence, "unsupported_hybrid")
        proposal = serialize_source_candidates({k: (v,) for k, v in selected.items()})
        context = dict(facts.quality_context, proposed_sources=proposal,
                       stale_identities=stale)
        evidence.update(unique_expert_identities=stale,
                        checkpoint_gap=facts.resume_step - facts.latest_checkpoint_step)
        decision = self._admit_hybrid(replace(facts, quality_context=context),
                                      checkpoint, evidence, classes, tuple(stale))
        if decision.mode is not RecoveryMode.HYBRID:
            return decision
        return _Selected(decision.mode, decision.reason, decision.evidence, selected=selected)

    def select(self, facts, decision):
        if isinstance(decision, _Selected):
            return decision.selected
        if decision.mode is not RecoveryMode.CHECKPOINT:
            raise RecoveryRejected("no approved multi-source assignment")
        return DeterministicStateSourcePlanner().select(facts, decision)
