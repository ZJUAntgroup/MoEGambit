"""Exact-first bundle planning and opt-in CPU staging for frozen assignments."""

from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Callable, Mapping

from ..adapters.base import StateSources
from ..errors import RecoveryRejected, StateUnavailable
from ..state.catalog import StateSource, StateSourceKind as Kind
from ..state.version import StateVersion, newest_common_version


@dataclass(frozen=True)
class Bundle:
    """One adapter-defined consistency group including all optimizer slots."""
    identities: tuple[str, ...]
    routed_expert: bool = False


def propose_bundles(groups, inventory, committed: StateVersion):
    """Requires an R1-verified inventory scoped to one job, layout and epoch.

    Returns a tentative selection and stale mask for coordinator admission.
    """
    groups = tuple(groups)
    keys = [key for group in groups for key in group.identities]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(inventory):
        raise RecoveryRejected("incomplete or overlapping state partition")
    selected, stale = {}, []
    order = (Kind.LOCAL, Kind.PEER, Kind.MEMORY_REPLICA, Kind.CHECKPOINT)
    for group in groups:
        if not group.identities:
            raise RecoveryRejected("empty consistency group")
        candidates = {k: tuple(inventory[k]) for k in group.identities}
        version = committed
        if not all(any(s.kind in order and s.version == committed for s in options)
                   for options in candidates.values()):
            if not group.routed_expert:
                raise RecoveryRejected("current non-expert state unavailable")
            version = newest_common_version(
                [s.version for s in options if s.kind is Kind.CHECKPOINT
                 and 0 <= s.version.committed_step < committed.committed_step
                 and s.version.recovery_epoch <= committed.recovery_epoch]
                for options in candidates.values()
            )
            if version is None:
                raise RecoveryRejected("no complete historical expert")
            stale.extend((k, version) for k in candidates)
        for key, options in candidates.items():
            selected[key] = min(
                (s for s in options if s.version == version and s.kind in order
                 and (version == committed or s.kind is Kind.CHECKPOINT)),
                key=lambda s: (order.index(s.kind), s.locator),
            )
    return selected, tuple(sorted(stale))


def plan_bundles(groups, inventory, committed, *, admit=None):
    selected, stale = propose_bundles(groups, inventory, committed)
    if stale and (admit is None or admit(stale) is not True):
        raise RecoveryRejected("mixed versions require explicit R2 approval")
    return selected


@dataclass(frozen=True, eq=False)
class ReadBatch:
    """One side-effect-free CPU read per shard, shared by all its identities."""
    read: Callable[[], Mapping[str, object]]
    main_thread: bool = False


def _read(loader, entries):
    result = loader(entries)
    for key in entries:
        if key not in result or result[key] is None:
            raise StateUnavailable(f"missing staged state for {key}")
    return result


class StagingResolver:
    """Register only thread-safe CPU loaders. Never schedule collectives here."""

    def __init__(self, loaders):
        self.loaders = dict(loaders)

    def resolve(self, plan):
        batches = {}
        for key, source in sorted(plan.state_sources.items()):
            if not isinstance(source, StateSource) or source.locator not in self.loaders:
                raise StateUnavailable(f"unregistered source for {key}")
            loader = self.loaders[source.locator]
            group = id(loader) if getattr(loader, "batch_by_loader", False) is True else source.locator
            batches.setdefault(group, (loader, {}))[1][key] = source
        pending = {}
        for loader, entries in batches.values():
            batch = ReadBatch(lambda fn=loader, data=MappingProxyType(entries): _read(fn, data),
                              main_thread=getattr(loader, "main_thread", False))
            pending.update(dict.fromkeys(entries, batch))
        return StateSources(pending)


@contextmanager
def stage(sources, *, workers=4, timeout=120):
    """Start after quiescence. Join before mutation. Discard failed reads."""
    batches = dict.fromkeys(v for v in sources.by_identity.values() if isinstance(v, ReadBatch))
    if not batches:
        yield lambda: sources
        return
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid staging timeout")
    pool = ThreadPoolExecutor(max_workers=min(workers, len(batches)), thread_name_prefix="mg-io")
    try:
        futures = {batch: pool.submit(batch.read) for batch in batches if not batch.main_thread}
        for batch in batches:
            if batch.main_thread:
                futures[batch] = Future()
                futures[batch].set_result(batch.read())

        def finish():
            done, pending = wait(futures.values(), timeout=timeout, return_when=FIRST_EXCEPTION)
            for key, batch in sources.by_identity.items():
                if isinstance(batch, ReadBatch) and futures[batch] in done:
                    error = futures[batch].exception()
                    if error is not None:
                        raise StateUnavailable(f"staging failed for {key}: {error}") from error
            if pending:
                raise StateUnavailable("CPU stage timed out")
            resolved = {}
            for key, value in sources.by_identity.items():
                if isinstance(value, ReadBatch):
                    try:
                        value = futures[value].result()[key]
                    except Exception as exc:
                        raise StateUnavailable(f"staging failed for {key}") from exc
                    if value is None:
                        raise StateUnavailable(f"empty staged state for {key}")
                resolved[key] = value
            return StateSources(resolved)

        yield finish
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
