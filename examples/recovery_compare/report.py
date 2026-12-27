"""Validate a completed experiment and print one Markdown table per run."""
import argparse
import json
import math
import statistics
from pathlib import Path


def report(path):
    if not (path / "PASSED").is_file():
        raise ValueError(f"missing PASSED in {path}")
    config = json.loads((path / "config.json").read_text())
    n = config["repeats"]
    simulated = "modes" in config
    if simulated:
        arms = config["modes"]
        arm, rep, first = "mode", "repetition", "first_commit_s"
        repeats = range(1, n+1)
    else:
        arms = config.get("arms", ("cold_checkpoint", "warm_checkpoint", "warm_peer", "warm_fused"))
        arm, rep, first = "arm", "rep", "to_first_commit_s"
        repeats = range(n)
    rows = {}
    for line in (path / "trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        if simulated and r["warmup"]:
            continue
        key = r[arm], r[rep]
        if key in rows or (not simulated and r["exact"] is not True):
            raise ValueError(f"duplicate or inexact result {key}")
        # Early exit-test records retained the four disjoint phases separately.
        if not simulated and "recovery_replay_s" not in r:
            r["recovery_replay_s"] = sum(r[k] for k in (
                "confirm_s", "switch_ready_s", "join_s", "restore_s", "replay_s"))
        rows[key] = r
    if set(rows) != {(a, i) for a in arms for i in repeats}:
        raise ValueError("missing or unpaired results")
    for i in repeats:
        if len({rows[a,i]["digest"] for a in arms}) != 1:
            raise ValueError(f"state mismatch at repetition {i}")

    def timing(rs, key):
        xs = [1000*r[key] for r in rs]
        if not all(math.isfinite(x) and x >= 0 for x in xs):
            raise ValueError(f"invalid {key}")
        # Report nearest-rank tail only when there are enough observations.
        median = f"{statistics.median(xs):.2f}"
        return median if n < 20 else median + f" / {sorted(xs)[math.ceil(.95*n)-1]:.2f}"

    fault = "state erasure" if simulated else "worker exit"
    label = "p50" if n < 20 else "p50 / p95"
    name = path.parent.name if path.name == "run" else path.name
    lines = [f"### {name} ({fault}, {config['backend']}, torch {config['torch']})",
             f"Rank {config['failed']}, fault step {config['fault']}, "
             f"latest checkpoint {config['save']}, end {config['end']}, n={n}. Times in ms ({label}).",
             "", "| Mode | Replay steps | Recovery through replay | First new commit | Window |",
             "|---|---:|---:|---:|---:|"]
    for a in arms:
        rs = [rows[a,i] for i in repeats]
        if len({r["replay_steps"] for r in rs}) != 1:
            raise ValueError(f"inconsistent replay steps for {a}")
        times = [timing(rs, key) for key in ("recovery_replay_s", first, "window_s")]
        lines.append(f"| {a} | {rs[0]['replay_steps']} | " + " | ".join(times) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    print("\n\n".join(report(p) for p in parser.parse_args().runs))
