"""CPU control-plane benchmark. No GPU work or external watcher required."""
import argparse
import json
import logging
import math
import os
from pathlib import Path
import statistics
import tempfile
import threading
import time
from types import SimpleNamespace

from moegambit.runtime.hot_spare import AgentSupervisor
from moegambit.runtime.watcher_client import WatcherEndpoint


def trial(root, workers, delay, target):
    agent = AgentSupervisor(
        endpoint=WatcherEndpoint("127.0.0.1", 1), run_id="bench", physical_node=1,
        role="standby", advertise_addr="127.0.0.1", command=("bench",),
        heartbeat_interval=1, startup_timeout=2,
    )
    agent._resident_num_workers = workers
    agent._resident_session_id = "bench"
    agent._resident_control_dir = root
    agent._resident_process = SimpleNamespace(poll=lambda: None)

    def ready(rank):
        path = root / f"ready_bench_{rank}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(session_id="bench", local_rank=rank)))
        tmp.replace(path)

    for rank in range(1, workers):
        ready(rank)
    late = threading.Timer(delay, ready, args=(0,))
    if delay:
        late.start()
    else:
        ready(0)
    try:
        start = time.monotonic()
        success = agent._activate_resident_standby(
            command=agent.command, environment={}, logical_node=0, epoch=1,
            target_local_rank=target,
        )
        elapsed = (time.monotonic() - start) * 1000
        record = json.loads((root / "activate_bench.json").read_text())
        if not success or record["target_local_rank"] != target:
            raise RuntimeError("incorrect activation")
        return elapsed
    finally:
        if delay:
            late.cancel()
            late.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--delay-ms", type=float, default=300)
    args = parser.parse_args()
    if args.workers < 2 or args.repeats < 1 or not (0 < args.delay_ms < math.inf):
        parser.error("need at least two workers, positive repeats and finite positive delay")
    logging.getLogger("moegambit.runtime.hot_spare").setLevel(logging.ERROR)
    os.environ["MOEGAMBIT_STANDBY_RESIDENT"] = "1"
    os.environ["MOEGAMBIT_STANDBY_READY_TIMEOUT"] = str(5 + args.delay_ms / 1000)
    for delay in (0, args.delay_ms / 1000):
        trials = {"all_workers": [], "rank_1": []}
        for i in range(args.repeats + 1):
            for label in list(trials)[::(-1 if i % 2 else 1)]:
                with tempfile.TemporaryDirectory() as directory:
                    elapsed = trial(Path(directory), args.workers, delay,
                                    None if label == "all_workers" else 1)
                if i:
                    trials[label].append(elapsed)
        print(json.dumps(dict(workers=args.workers, late_rank=0, delay_ms=delay * 1000,
                              median_ms={k: statistics.median(v) for k, v in trials.items()},
                              samples_ms=trials)))


if __name__ == "__main__":
    main()
