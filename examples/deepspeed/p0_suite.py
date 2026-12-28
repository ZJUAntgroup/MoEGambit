"""Run once per physical node. Synchronize via a fresh shared suite directory."""
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import shutil
import subprocess
import sys
import time

env = os.environ
flags = ["MOEGAMBIT_ZERO2_REPLICA_OVERLAP", "MOEGAMBIT_DIRECT_RECEIVE",
         "MOEGAMBIT_LOCAL_PAIRS", "MOEGAMBIT_PARALLEL_WARMUP"]
arms = {"sync": "0000", "overlap": "1000", "direct": "1100",
        "pairs": "1010", "warmup": "1001", "all": "1111"}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def report(root):
    contract = read(root / "node0/config.json")
    rows = []
    for name in contract["runs"]:
        arm = name.split("_")[0]
        state = root / name / contract["case"] / "state"
        result = read(state / "completed.json")
        stats = result["rank0_replica_stats"]
        seconds = result["rank0_window_seconds"]
        loss = result["rank0_final_loss"]
        resume = result["safe_point_to_next_step_s"]
        fault = contract["nodes"] == 5
        direct = 0
        if fault:
            repl = read(state / "replacement.json")
            marker = read(state / "fault_injected.json")
            direct = repl["optimizer_direct_receive_bytes"]
            if (marker["rank"] != 1 or marker["step"] != 12 or repl["resume_step"] != 12
                    or repl["rollback_steps"] != 0 or not resume or not 0 < resume <= seconds
                    or (direct > 0) != (arms[arm][1] == "1")):
                raise ValueError(f"fault or direct receive check failed: {name}")
        if (result["world_size"] != 32 or result["rank0_window_start_step"] != 0
                or result["global_step"] != 16 or not math.isfinite(loss)
                or not math.isfinite(seconds) or seconds <= 0 or stats["pending_step"] is not None
                or stats["aborted"] or stats["overlap"] != (arm != "sync")
                or result["pipeline_parallel_size"] != (4 if fault else 1)
                or result["expert_parallel_size"] != 8):
            raise ValueError(f"invalid completion: {name}")
        rows.append(dict(run=name, arm=arm, seconds=seconds, recovery_s=resume,
                         ack_wait_s=stats["ack_wait_seconds"], direct_bytes=direct, loss=loss))
    with (root / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = {key: statistics.median(r[key] for r in group)
                        for key in ("seconds", "recovery_s", "ack_wait_s") if group[0][key] is not None}
    write(root / "result.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    mode = sys.argv[1]
    suite = env["SUITE_ID"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", suite):
        raise ValueError("invalid SUITE_ID")
    root = Path(env.get("LOG_DIR", "/personal/111result/shardmend/p0")) / suite
    if mode == "results":
        return report(root)
    nodes = {"32": 4, "40": 5}[mode]
    rank = int(env["NODE_RANK"])
    dry = env.get("DRY_RUN", "0") == "1"
    repeats = int(env.get("REPEATS", "1"))
    port = int(env.get("MASTER_PORT", "20640"))
    if not 0 <= rank < nodes or not 1 <= repeats <= 10 or not 1024 <= port <= 63000:
        raise ValueError("invalid NODE_RANK, REPEATS or MASTER_PORT")
    active = list(arms)[:2] if nodes == 4 else ["overlap", "direct", "pairs", "warmup", "all"]
    runs = [f"{a}_{i+1}" for i in range(repeats) for a in (active if i % 2 == 0 else active[::-1])]
    data = env.get("DATA_PATH", "/zds/top-k/datasets/math_en/b467d896c7031a9e8d71457e94967b4b5348b079/data_text_document")
    spare = env["ELASTIC_WATCHER_ADDR"] if nodes == 5 else ""
    checkpoint = Path(env.get("CKPT_ROOT", "/zds/shardmend_p0_ckpts")) / suite
    config = dict(nodes=nodes, runs=runs, master=env["MASTER_ADDR"], port=port, spare=spare,
                  case="hot_swap_pp4_ep8" if nodes == 5 else "zero2_pp1_ep8",
                  data=data, checkpoint=str(checkpoint), seq=env.get("SEQ_LENGTH", "1024"))
    local = root / f"node{rank}"

    def barrier(label):
        if dry:
            return
        write(local / label, config)
        deadline = time.monotonic() + 1800
        while True:
            if list(root.glob("node*/FAILED")):
                raise RuntimeError("peer failed, inspect node logs")
            paths = [root / f"node{n}" / label for n in range(nodes)]
            if all(p.is_file() for p in paths):
                if any(read(p) != config for p in paths):
                    raise ValueError("node configurations disagree")
                return
            if time.monotonic() > deadline:
                raise TimeoutError(label)
            time.sleep(2)

    if not dry:
        if not root.is_absolute() or not checkpoint.is_absolute():
            raise ValueError("shared absolute paths required")
        local.mkdir(parents=True, exist_ok=False)
    try:
        if not dry:
            for suffix in (".idx", ".bin"):
                if not Path(data + suffix).stat().st_size:
                    raise ValueError("empty dataset")
            if rank == 0 and nodes == 5:
                checkpoint.mkdir(parents=True, exist_ok=False)
        barrier("config.json")
        for i, name in enumerate(runs):
            if not dry and nodes == 5 and rank == 0:
                free = shutil.disk_usage(checkpoint).free / (1024 ** 3)
                print(f"checkpoint free space: {free:.1f} GiB", flush=True)
                if free < float(env.get("MIN_FREE_GIB", "0")):
                    raise RuntimeError("below MIN_FREE_GIB on checkpoint volume")
            base = port + 20 * i
            opts = dict(env, TRAINING_NNODES="4", NPROC_PER_NODE="8", SPARE_NODE_RANK="4",
                        MASTER_PORT=str(base), MOEGAMBIT_HOT_SPARE_COORDINATOR_PORT=str(base+10),
                        MOEGAMBIT_HOT_SPARE_COORDINATOR_ADDR=spare, RESET_RUN="0",
                        RUN_ID=name, RUN_ROOT=str(root), P0_CKPT_ROOT=str(checkpoint),
                        TEST_MODE="hot_swap" if nodes == 5 else "zero2", HOT_SWAP_PP="4",
                        EP_SIZE="8", TRAIN_ITERS="16", SAVE_INTERVAL="10", FAULT_INJECT_STEP="12",
                        FAULT_INJECT_NODE="0", FAULT_INJECT_LOCAL_RANK="1", DATA_PATH=data,
                        MOEGAMBIT_GPU_LAYER_RESTORE="0", MOEGAMBIT_DEEPSPEED_RECOVERY_COMM_WARMUP="1",
                        SEQ_LENGTH=config["seq"], MICRO_BATCH_SIZE="1", GRADIENT_ACCUMULATION_STEPS="4",
                        DEEPSPEED_HOSTFILE=f"/tmp/shardmend-{suite}-{rank}-{base}.hosts")
            opts.update(zip(flags, arms[name.split("_")[0]]))
            print(name, local / (name + ".log"), flush=True)
            cmd = ["bash", "test_deepspeed_hotspare_replace.sh"]
            barrier(name + ".ready")
            if dry:
                subprocess.run(cmd, env=opts, check=True)
            else:
                with (local / (name + ".log")).open("w") as log:
                    subprocess.run(cmd, env=opts, stdout=log, stderr=subprocess.STDOUT, check=True)
            barrier(name)
        if not dry and rank == 0:
            report(root)
        barrier("done")
    except BaseException:
        if not dry:
            (local / "FAILED").touch()
        raise


if __name__ == "__main__":
    main()
