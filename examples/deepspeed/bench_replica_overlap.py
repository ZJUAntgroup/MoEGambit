"""Two CPU AdamW workers with real peer TCP, using sleep for forward/backward."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from statistics import median
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from moegambit.adapters.deepspeed.integration import (
    DeepSpeedRecoveryRuntime, DeepSpeedRuntimeSettings,
)
from moegambit.adapters.deepspeed.zero2 import DeepSpeedZero2Replica
from moegambit.replication import Zero2MemoryReplicaManager, apply_optimizer_snapshot


class Loopback:
    def __init__(self):
        self.cv = threading.Condition()
        self.endpoints = {}

    def publish(self, key, port, src_rank, dst_rank):
        with self.cv:
            self.endpoints[key] = dict(host="127.0.0.1", port=port,
                                       src_rank=src_rank, dst_rank=dst_rank)
            self.cv.notify_all()
        return True

    def wait(self, key, timeout):
        with self.cv:
            return self.cv.wait_for(lambda: self.endpoints.get(key), timeout)


def worker(rank, elements, registry, overlap):
    master = torch.nn.Parameter(torch.full((elements,), float(rank + 1)))
    master.grad = torch.full_like(master, (rank + 1) / 8)
    adam = torch.optim.AdamW([master], lr=0.001, foreach=False)

    def update():
        adam.step()
        engine.global_steps += 1

    engine = SimpleNamespace(
        global_steps=0, _take_model_step=update,
        optimizer=SimpleNamespace(optimizer=adam, single_partition_of_fp32_groups=[master]),
    )
    settings = DeepSpeedRuntimeSettings(
        hot_swap=False, zero2=True, checkpoint_dir=None, checkpoint_interval=0,
        recovery_epoch=0, replica_timeout=15,
    )
    with patch.dict(os.environ, {"MOEGAMBIT_ZERO2_REPLICA_OVERLAP": str(int(overlap))}):
        runtime = DeepSpeedRecoveryRuntime(engine, settings)
    replica = DeepSpeedZero2Replica(engine)
    runtime.zero2 = replica
    replica._group_indices["pair"] = (0,)
    replica.managers["pair"] = Zero2MemoryReplicaManager(
        rank, replica._tensor_refs, replica._scalar_refs, registry.publish, registry.wait,
        timeout=settings.replica_timeout, bind_host="127.0.0.1", buffer_slots=1,
    )
    # Materialize Adam moments outside the timed window.
    adam.step()
    return runtime


def trial(args, overlap):
    registry = Loopback()
    workers = [worker(i, args.elements, registry, overlap) for i in range(2)]
    ready = threading.Barrier(2, timeout=20)

    def train(runtime):
        replica = runtime.zero2
        replica.managers["pair"].start_transport([0, 1])
        replica.after_step(0)
        replica.wait_until_replicated(0)
        runtime.step_transaction.mark_optimizer_snapshot(0)
        runtime._install_optimizer_step_hook()
        ready.wait()
        start = time.perf_counter()
        for _ in range(args.steps):
            if args.compute_ms:
                time.sleep(args.compute_ms / 1000)
            runtime.engine._take_model_step()
        runtime.flush_replica(args.steps)
        elapsed = time.perf_counter() - start
        stats = runtime.replica_stats()
        if stats["confirmed_updates"] != args.steps or stats["pending_step"] is not None:
            raise RuntimeError("unconfirmed training updates")
        return elapsed, stats["ack_wait_seconds"]

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            times = list(pool.map(train, workers))
        # Restore into the other worker's layout, then verify all Adam state.
        for index, source in enumerate(workers):
            snapshot = workers[1 - index].zero2.export_peer_snapshots(args.steps)["pair"]
            destination = worker(index, args.elements, registry, overlap).zero2
            apply_optimizer_snapshot(snapshot, destination._tensor_refs(),
                                     destination._scalar_refs(), restore_expert=True)
            for check in ("restored", "next_update"):
                if check == "next_update":
                    for replica in (destination, source.zero2):
                        replica.optimizer.optimizer.step()
                actual = {ref.identity: ref.tensor for ref in destination._tensor_refs()}
                expected = {ref.identity: ref.tensor for ref in source.zero2._tensor_refs()}
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return [max(col) * 1000 / args.steps for col in zip(*times)]
    finally:
        for runtime in workers:
            runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compute-ms", type=float, default=6)
    parser.add_argument("--elements", type=int, default=262144)
    args = parser.parse_args()
    if min(args.steps, args.repeats, args.elements) < 1 or args.compute_ms < 0:
        parser.error("supply positive counts and nonnegative compute time")
    torch.set_num_threads(1)
    results = {False: [], True: []}
    for i in range(args.repeats + 1):
        for mode in ((False, True) if i % 2 == 0 else (True, False)):
            sample = trial(args, mode)
            if i:
                results[mode].append(sample)
    output = dict(vars(args), transport="CPU loopback TCP", verified=True)
    for mode, name in [(False, "sync"), (True, "overlap")]:
        steps, waits = zip(*results[mode])
        output[name] = dict(median_step_ms=median(steps), median_ack_wait_ms=median(waits),
                            step_ms=steps, ack_wait_ms=waits)
    output["step_reduction_pct"] = 100 * (
        1 - output["overlap"]["median_step_ms"] / output["sync"]["median_step_ms"]
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
