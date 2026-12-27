"""Framework-independent, read-only detector; no injection or recovery inputs."""

import collections
import json
import math
from pathlib import Path


def calibrate(
    directories,
    workers,
    warmup_steps=3,
    floor=2.0,
    factor=4.0,
    confirm=0.4,
    warmup_timeout=60.0,
    startup_timeout=120.0,
    expected_steps=None,
):
    """Freeze per-rank budgets using only separate, completed healthy runs."""
    ranks = {}
    for rank in range(workers):
        phases, steps = collections.defaultdict(list), []
        for directory in directories:
            path = Path(directory) / 'progress' / f'{rank}.jsonl'
            events = [json.loads(line) for line in path.read_text().splitlines()]
            previous, boundary = None, None
            for event in events:
                if previous is not None and previous['step'] >= warmup_steps:
                    elapsed = event['monotonic'] - previous['monotonic']
                    if elapsed < 0 or not math.isfinite(elapsed):
                        raise ValueError(f'Invalid calibration timeline: {path}')
                    phases[previous['phase']].append(elapsed)
                if event['phase'] == 'train_step.after':
                    if boundary is not None and event['step'] >= warmup_steps:
                        steps.append(event['monotonic'] - boundary)
                    boundary = event['monotonic']
                previous = event
            if (
                previous is None
                or previous['phase'] != 'train_step.after'
                or (expected_steps is not None and previous['completed_updates'] != expected_steps)
            ):
                raise ValueError(f'Incomplete healthy timeline: {path}')
        if len(steps) < 8:
            raise ValueError(f'Insufficient steady steps for rank {rank}')

        def budget(values):
            ordered = sorted(values)
            p99 = ordered[max(0, math.ceil(len(ordered) * 0.99) - 1)]
            return dict(samples=len(values), p99=p99, seconds=max(floor, factor * p99))

        ranks[str(rank)] = dict(
            step=budget(steps), phases={p: budget(v) for p, v in phases.items()}
        )
    return dict(
        version=1,
        warmup_steps=warmup_steps,
        confirm_seconds=confirm,
        minimum_samples=3,
        maximum_sample_gap=2.5,
        warmup_timeout=warmup_timeout,
        startup_timeout=startup_timeout,
        floor_seconds=floor,
        factor=factor,
        ranks=ranks,
        calibration_runs=[str(p) for p in directories],
    )


class Detector:
    """CPU activity is context, never a claim about the cause of a stall."""

    def __init__(self, policy, started, expected_steps):
        self.policy = policy
        self.started = started
        self.expected_steps = expected_steps
        self.tracks = {}

    def update(self, row, cpu_cores=None):
        now = row['monotonic']
        key = row['pid'], row.get('birth', row.get('start'))
        track = self.tracks.setdefault(key, dict(pending=None, active=False, episodes=0))
        progress = row.get('progress', {})
        completed = progress.get('completed_updates', 0)
        complete = completed >= self.expected_steps
        phase_age = max(0, now - progress.get('monotonic', now))
        update_age = max(0, now - progress.get('completed_monotonic', now))
        limits = self.policy['ranks'].get(str(row['rank']))
        status, reasons, expired, immediate = 'progressing', [], False, False
        if row.get('observation_error') or row['state'] == 'unknown':
            status = 'observation_unavailable'
        elif not row.get('identity_matches', True) and row['state'] not in ('exited', 'Z', 'X'):
            status = 'pid_reused'
        elif row['state'] in ('exited', 'Z', 'X'):
            status = 'process_completed' if complete else 'process_exited'
            immediate = status == 'process_exited'
        elif row['state'] in ('T', 't'):
            status, immediate = 'process_stopped', True
        elif limits is None:
            status = 'uncalibrated_rank'
        elif complete:
            status = 'training_complete'
        elif not progress:
            status = 'initializing'
            expired = now - self.started >= self.policy['startup_timeout']
            reasons = ['startup_budget'] if expired else []
        elif completed < self.policy['warmup_steps']:
            status = 'warming_up'
            expired = update_age >= self.policy['warmup_timeout']
            reasons = ['warmup_budget'] if expired else []
        else:
            phase_limit = limits['phases'].get(progress.get('phase'), limits['step'])['seconds']
            if phase_age >= phase_limit:
                reasons.append('phase_budget')
            if update_age >= limits['step']['seconds']:
                reasons.append('completed_update_budget')
            expired = bool(reasons)

        confirmed = immediate
        if expired:
            pending = track['pending']
            if (
                pending is None
                or pending['completed'] != completed
                or now - pending['last'] > self.policy['maximum_sample_gap']
            ):
                pending = dict(since=now, last=now, samples=0, completed=completed)
                track['pending'] = pending
            pending['samples'] += 1
            pending['last'] = now
            confirmed = (
                pending['samples'] >= self.policy['minimum_samples']
                and now - pending['since'] >= self.policy['confirm_seconds']
            )
            status = 'progress_stall' if confirmed else 'suspected_stall'
        else:
            track['pending'] = None

        transition = None
        if confirmed and not track['active']:
            track['episodes'] += 1
            transition = 'opened'
        elif track['active'] and not confirmed:
            transition = 'ended'
        track['active'] = confirmed
        return dict(
            monotonic=now,
            pid=row['pid'],
            rank=row['rank'],
            status=status,
            alert=confirmed,
            episode_event=transition,
            episode_id=f"{row['pid']}:{key[1]}:{track['episodes']}",
            reasons=reasons,
            phase=progress.get('phase'),
            step=progress.get('step'),
            completed_updates=completed,
            phase_age_seconds=phase_age,
            update_age_seconds=update_age,
            cpu_cores=cpu_cores,
        )
