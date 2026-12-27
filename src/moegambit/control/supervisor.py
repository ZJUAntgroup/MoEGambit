"""Supervisor for a single recovery epoch with site-provided process controls."""
from concurrent.futures import ThreadPoolExecutor
from ..detection.diagnosis import recovery_route
from ..runtime.recovery_plan import RecoveryMode
from ..state.catalog import StateSource, StateSourceKind


def _check_local_sources(plan, eligible, site):
    """Recheck only the Keepers actually selected, before launching any worker."""
    owners = set()
    for source in plan.state_sources.values():
        if not isinstance(source, StateSource):
            raise RuntimeError("unverified recovery source")
        if source.kind is StateSourceKind.LOCAL:
            rank = source.metadata.get("rank")
            if (type(rank) is not int or rank not in eligible
                    or not source.metadata.get("generation")
                    or source.version.committed_step != plan.resume_step):
                raise RuntimeError("ineligible local recovery source")
            owners.add(rank)
    if owners and not owners.issubset(set(site.healthy_devices()).intersection(site.keeper_ranks())):
        raise RuntimeError("local device or keeper lost during planning")


def recover_once(samples, world_size, site):
    """site holds the epoch lease. Its process and collective calls must be bounded."""
    route, failed = recovery_route(samples, world_size, isolated=(), committed=False,
                                   healthy_devices=(), keeper_ranks=())
    if route != "request_isolation":
        return route
    terminal = False
    try:
        terminal = True
        isolated = tuple(site.isolate(failed))
        terminal = False
        if set(failed) != set(isolated):
            terminal = True
            return site.abort()
        committed = site.freeze_survivors(failed)
        route, local = recovery_route(samples, world_size, isolated=isolated,
                                      committed=committed, healthy_devices=site.healthy_devices(),
                                      keeper_ranks=site.keeper_ranks())
        if route != "plan":
            raise RuntimeError("no agreed commit")
        assignment = site.prepare(failed, local)
        plan = assignment.plan
        if tuple(sorted(plan.failed_ranks)) != tuple(failed):
            raise RuntimeError("fault set changed")
        if plan.mode is RecoveryMode.ABORT:
            terminal = True
            return site.abort()
        if plan.mode is RecoveryMode.CHECKPOINT:
            raise RuntimeError("checkpoint selected")
        _check_local_sources(plan, local, site)
        with ThreadPoolExecutor(1) as pool:
            replacement = pool.submit(site.launch_replacements, assignment)
            site.rebuild_survivors(assignment)
            if replacement.result() is not True:
                raise RuntimeError("replacement unavailable")
        if site.await_commit(assignment, plan.resume_step + 1) is not True:
            raise RuntimeError("no global commit")
        return "committed"
    except Exception as exc:
        if terminal:
            raise
        return site.restart(str(exc))
