"""Evidence only. No injection events, model imports or recovery authority."""


def cycle_nodes(waits):
    """Single-owner resources, one simultaneous snapshot. Exclude upstream waiters."""
    seen = set()
    members = set()
    for start in waits:
        path = {}
        node = start
        while node in waits and node not in seen:
            path[node] = len(path)
            seen.add(node)
            node = waits[node]
        if node in path:
            members.update(list(path)[path[node]:])
    return sorted(members)


def intervention(decision):
    """An advisory for the supervisor. No action here authorizes a GPU read."""
    finding = decision['finding']
    if finding == 'incomplete':
        return 'check_observer'
    if finding == 'process_exited':
        return 'request_isolation'
    if finding == 'no_alarm':
        return 'observe'
    # A confirmed stall or SIGSTOP can still resolve without worker replacement.
    return 'investigate'


def diagnose(samples, world_size, waits=None):
    """One poll, one job generation. Wait maps must be live, local to each rank."""
    rows = {r['rank']: r for r in samples}
    unavailable = {'observation_unavailable', 'pid_reused', 'uncalibrated_rank'}
    if (len(samples) != world_size or set(rows) != set(range(world_size))
            or any(r['status'] in unavailable for r in samples)):
        return dict(finding='incomplete', rank=None)
    evidence = {}
    for rank, row in rows.items():
        if row['status'] in ('process_stopped', 'process_exited'):
            evidence[rank] = row['status']
        elif row['alert'] and cycle_nodes((waits or {}).get(rank, {})):
            evidence[rank] = 'circular_wait'
    if len(evidence) == 1:
        rank, finding = next(iter(evidence.items()))
        return dict(finding=finding, rank=rank)
    stalled = sorted(rank for rank, row in rows.items() if row['alert'])
    return dict(finding='ambiguous' if stalled else 'no_alarm', rank=None, affected=stalled)


def recovery_route(samples, world_size, *, isolated, committed, healthy_devices,
                   keeper_ranks, waits=None):
    """Return a supervisor action. Only R1 and the coordinator authorize reads."""
    diagnosis = diagnose(samples, world_size, waits)
    exited = sorted(row['rank'] for row in samples if row['status'] == 'process_exited')
    if diagnosis['finding'] == 'incomplete' or not exited:
        return intervention(diagnosis), ()
    # A stopped or completed process cannot take part in survivor quiescence.
    # Stalled peers may simply be blocked by the exited rank.
    if any(row['status'] in ('process_stopped', 'process_completed') for row in samples):
        return 'investigate', ()
    if not set(exited).issubset(isolated):
        return 'request_isolation', tuple(exited)
    if committed is not True:
        return 'restart', ()
    candidates = set(exited).intersection(healthy_devices, keeper_ranks)
    return 'plan', tuple(sorted(candidates))
