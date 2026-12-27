"""64 allocated GPUs, EDP=2, matched controlled-failure effective-MFU experiment."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


class PeerNodeFailed(RuntimeError):
    def __init__(self, report, details):
        self.report = report
        super().__init__(f"Another node failed. Original report: {report}\n{details}")


class PhaseFailed(RuntimeError):
    def __init__(self, phase, returncode, log):
        self.phase = phase
        self.returncode = returncode
        self.log = log
        super().__init__(f"{phase} exited with code {returncode}. Local log: {log}")


class RunAlreadyStarted(RuntimeError):
    pass


def check_node_failures(root):
    failures = []
    for report in root.glob("FAILED.node_*.json"):
        failure = json.loads(report.read_text())
        if not failure.get("caused_by"):
            failures.append((failure["time"], report, failure))
    if failures:
        _, report, failure = min(failures, key=lambda item: (item[0], item[1]))
        details = failure["error"]
        if failure.get("log_tail"):
            details += f"\nTail of {failure['log']}:\n{failure['log_tail']}"
        raise PeerNodeFailed(report, details)


def write_node_failure(root, node, error):
    failure = {"node": node, "time": time.time(), "error": traceback.format_exc()}
    if isinstance(error, PeerNodeFailed):
        # Keep the primary traceback in the original node's report.
        failure.update(caused_by=str(error.report), error=str(error).splitlines()[0])
    if isinstance(error, PhaseFailed):
        failure.update(phase=error.phase, returncode=error.returncode, log=str(error.log))
        with error.log.open("rb") as stream:
            stream.seek(max(0, error.log.stat().st_size - 12000))
            failure["log_tail"] = stream.read().decode("utf-8", errors="replace")
        print(failure["log_tail"], file=sys.stderr, flush=True)
    atomic(root / f"FAILED.node_{node}.json", failure)


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)); temp.replace(path)


def config():
    node = int(os.environ.get("NODE_RANK", "0"))
    if not 0 <= node < 8 or int(os.environ.get("NNODES", "8")) != 8 or int(os.environ.get("NPROC_PER_NODE", "8")) != 8:
        raise ValueError("requires exactly 8 nodes x 8 GPUs; NODE_RANK=0..7")
    run_id = os.environ.get("RUN_ID", "mfu64_edp2_01")
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("RUN_ID must be a simple unique directory name")
    peak = os.environ.get("GPU_PEAK_TFLOPS")
    peak = float(peak) if peak else None
    if peak is not None and (not math.isfinite(peak) or peak <= 0):
        raise ValueError("GPU_PEAK_TFLOPS must be a positive non-sparse BF16 per-card peak")
    profile = os.environ.get("MFU64_MODEL_PROFILE", "qwen3_30b_a3b")
    if profile == "qwen3_30b_a3b":
        layers, hidden, experts, heads, query_groups, expert_ffn = 48, 2048, 128, 32, 4, 768
    elif profile == "small_24x1024":
        layers, hidden, experts, heads, query_groups, expert_ffn = 24, 1024, 64, 16, 2, 384
    else:
        raise ValueError("MFU64_MODEL_PROFILE must be qwen3_30b_a3b or small_24x1024")
    fault_count = int(os.environ.get("MFU64_FAULT_COUNT", "3"))
    if fault_count not in (2, 3):
        raise ValueError("MFU64_FAULT_COUNT must be 2 or 3")
    budget_s = int(os.environ.get("WALL_BUDGET_SECONDS", "0"))
    if budget_s < 0:
        raise ValueError("WALL_BUDGET_SECONDS must be zero (unlimited) or positive")
    return {"node": node, "run_id": run_id, "code": str(Path(os.environ["CODE_DIR"]).resolve()),
            "root": str(Path(os.environ.get("LOG_DIR", "/personal/111result/mfu64")) / run_id),
            "ckpt": os.environ.get("CKPT_ROOT", f"/zds/moegambit/mfu64/checkpoints/{run_id}"),
            "data_cache": os.environ.get("DATA_CACHE_ROOT", f"/zds/moegambit/mfu64/data-cache/{run_id}"),
            "local_compiler_cache": os.environ.get("MFU64_LOCAL_COMPILER_CACHE") == "1",
            "host": os.environ["MASTER_ADDR"], "port": int(os.environ.get("MASTER_PORT", "20170")),
            "data": os.environ["DATA_PATH"], "tokenizer": os.environ["TOKENIZER_DIR"],
            "peak": peak, "budget_s": budget_s,
            "tp": 2, "pp": 4, "ep": 4, "edp": 2, "gpus": 64,
            "batch": 64, "micro_batch": 1, "seq": 4096,
            "start": 200, "end": 200 * (1 + fault_count), "cadence": 200,
            "faults": [390, 590, 790][:fault_count],
            "failed_rank": 1, "seed": 1234,
            "model_profile": profile, "heads": heads, "query_groups": query_groups,
            "expert_ffn": expert_ffn,
            "layers": int(os.environ.get("NUM_LAYERS", str(layers))),
            "hidden": int(os.environ.get("HIDDEN_SIZE", str(hidden))),
            "experts": int(os.environ.get("NUM_EXPERTS", str(experts))),
            "scope": "controlled safe-boundary restart vs restart-in-place state-loss peer simulation",
            "metric": "unique committed model FLOPs / (64 * per-GPU dense BF16 peak * measured arm wall time)"}


def training_command(c, phase, index, load, save, stop, arm):
    cmd = [sys.executable, "-u", "-m", "torch.distributed.run", "--nnodes=8", "--nproc_per_node=8",
           f"--node_rank={c['node']}", f"--master_addr={c['host']}", f"--master_port={c['port'] + index}",
           "--max_restarts=0", "--log-dir", str(phase / "torchrun" / f"node_{c['node']}"),
           "--redirects=3", "--tee=3",
           str(Path(__file__).with_name("mfu_pretrain.py")),
           "--use-mcore-models", "--transformer-impl", "transformer_engine",
           "--tensor-model-parallel-size", "2", "--pipeline-model-parallel-size", "4",
           "--expert-model-parallel-size", "4", "--sequence-parallel",
           "--legacy-tokenizer", "--tokenizer-type", "HuggingFaceTokenizer",
           "--tokenizer-model", c["tokenizer"],
           "--num-layers", str(c["layers"]), "--hidden-size", str(c["hidden"]),
           "--ffn-hidden-size", str(3*c["hidden"]), "--num-attention-heads", str(c["heads"]),
           "--group-query-attention", "--num-query-groups", str(c["query_groups"]), "--kv-channels", "128",
           "--seq-length", str(c["seq"]), "--max-position-embeddings", "40960",
           "--micro-batch-size", "1", "--global-batch-size", "64", "--train-iters", str(c["end"]),
           "--lr-decay-iters", str(c["end"]), "--exit-interval", str(stop),
           "--lr", "1e-4", "--min-lr", "1e-5", "--lr-decay-style", "cosine", "--lr-warmup-iters", "5",
           "--weight-decay", "0.1", "--clip-grad", "1.0", "--adam-beta1", "0.9", "--adam-beta2", "0.95",
           "--init-method-std", "0.02", "--normalization", "RMSNorm", "--disable-bias-linear",
           "--position-embedding-type", "rope", "--rotary-base", "1000000", "--swiglu",
           "--untie-embeddings-and-output-weights", "--bf16", "--seed", "1234",
           "--num-experts", str(c["experts"]), "--moe-ffn-hidden-size", str(c["expert_ffn"]),
           "--moe-router-topk", "8", "--moe-router-bias-update-rate", "1e-3",
           "--moe-router-dtype", "fp32", "--moe-router-score-function", "sigmoid",
           "--moe-router-enable-expert-bias", "--moe-router-load-balancing-type", "none",
           "--moe-aux-loss-coeff", "0", "--moe-token-dispatcher-type", "alltoall",
           "--data-path", c["data"], "--data-cache-path", c["data_cache"],
           "--split", "100,0,0", "--ckpt-format", "torch",
           "--save", str(save), "--save-interval", str(c["cadence"]), "--eval-iters", "0",
           "--log-interval", "1", "--log-throughput"]
    if c["model_profile"] == "qwen3_30b_a3b":
        cmd += ["--qk-layernorm", "--rotary-percent", "1.0", "--no-rope-fusion", "--no-bias-swiglu-fusion"]
    if load: cmd += ["--load", str(load)]
    if arm == "peer":
        for flag in ("enable", "health-mask", "rank-quarantine", "dispatch-quarantine-assert",
                     "dispatch-sanitize", "expert-directory", "replacement-protocol", "group-rebuild",
                     "dispatch-topology-refresh", "dense-param-sync", "stale-expert-restore",
                     "recovery-controller", "degraded-mode-policy", "reintegration-barrier",
                     "fault-injection", "restart-in-place", "full-peer-recovery"):
            cmd += ["--moe-moegambit-" + flag]
        cmd += ["--no-moe-moegambit-defer-optimizer-load", "--no-moe-moegambit-weights-first-recovery"]
    return cmd


def read_arm(root, c, arm, *, realized_work=False):
    timing_file = root / arm / "timing.json"
    if not timing_file.exists():
        return None
    timing = json.loads(timing_file.read_text())
    unique = {}
    skipped = set()
    for path in sorted((root / arm).glob("gen_*/commits.rank_0.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            step = row["step"]
            if c["start"] < step <= c["end"]:
                if row["skipped"] == 0:
                    unique[step] = row["flops"]
                elif row["skipped"] == 1:
                    skipped.add(step)
    expected = set(range(c["start"]+1, c["end"]+1))
    missing = expected - set(unique)
    fault_iterations = {step + 1 for step in c["faults"]}
    if missing and not (realized_work and arm == "peer" and missing <= skipped & fault_iterations):
        raise ValueError(f"{arm}: missing successful unique commits: {sorted(missing)[:15]}")
    if realized_work and arm == "peer" and skipped != missing:
        raise ValueError("peer: skip/commit log disagrees about which steps were not applied")
    finals = list((root / arm).glob("gen_*/complete.rank_*.json"))
    if len(finals) != 64: raise ValueError(f"{arm}: expected exactly 64 final-rank records, got {len(finals)}")
    for path in finals:
        rec = json.loads(path.read_text())
        if rec["last_step"] != c["end"] or not rec["expert_bias"] or rec["aux_loss_coeff"] != 0:
            raise ValueError(f"invalid completion/config: {path}")
        if arm == "peer" and (len(rec["peer_events"]) != len(c["faults"]) or
                any(e["path"] != "FULL_PEER_RECOVERY" for e in rec["peer_events"])):
            raise ValueError(f"peer recovery did not complete all {len(c['faults'])} planned events: {path}")
        if realized_work and arm == "peer":
            if rec["skipped"] != len(missing):
                raise ValueError(f"peer skip count differs across ranks: {path}")
            if {event["step"] for event in rec["peer_events"]} != fault_iterations:
                raise ValueError(f"peer recovery steps differ from the planned fault iterations: {path}")
    total = sum(unique.values()); seconds = timing["wall_seconds"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid measured wall time")
    metrics = {"unique_steps": len(unique), "unique_flops": total,
        "wall_seconds": seconds, "effective_tokens_per_second": len(unique)*c["batch"]*c["seq"]/seconds,
        "effective_mfu": total/(64*c["peak"]*1e12*seconds) if c["peak"] else None}
    if realized_work:
        if not math.isfinite(total) or total <= 0:
            raise ValueError(f"{arm}: invalid useful model FLOPs")
        metrics["unapplied_logical_steps"] = sorted(missing)
        metrics["useful_flops_per_second"] = total / seconds
    if metrics["effective_mfu"] is not None and metrics["effective_mfu"] > 1:
        raise ValueError("MFU > 100%; check hardware peak and FLOP model instead of reporting a pass")
    return metrics


def summarize(root, *, realized_work=False):
    root = Path(root); c = json.loads((root / "manifest.json").read_text())
    result = {"scope": c["scope"], "topology": "TP2 PP4 EP4 EDP2; 64 allocated GPUs",
              "target_relative_gain": .10, "arms": {}, "status": "incomplete",
              "quality_validation": "not measured by this performance stress experiment",
              "failure_detection_and_real_process_replacement": "excluded in peer simulation"}
    restart_source = Path(c.get("restart_source", root))
    if restart_source != root:
        result["restart_source"] = str(restart_source)
        result["peer_timing"] = "separate complete retry from the original seed checkpoint"
    for arm, source in (("restart", restart_source), ("peer", root)):
        metrics = read_arm(source, c, arm, realized_work=realized_work)
        if metrics is not None:
            result["arms"][arm] = metrics
    if realized_work:
        if len(result["arms"]) != 2:
            raise ValueError("Both measured arms are required for the realized-work report")
        restart, peer = result["arms"]["restart"], result["arms"]["peer"]
        gain = peer["useful_flops_per_second"] / restart["useful_flops_per_second"] - 1
        result.update(status="realized_work_report", planned_updates=c["end"] - c["start"],
                      equal_useful_work=math.isclose(restart["unique_flops"], peer["unique_flops"], rel_tol=1e-12),
                      relative_realized_work_mfu_gain=gain, realized_work_target_met=gain >= .10,
                      comparison="same logical endpoint; each arm credited only for successful unique updates",
                      relative_mfu_assumption="same GPU count and per-GPU peak throughput in both measured arms")
        atomic(root / "realized_work_result.json", result)
        return result
    if len(result["arms"]) == 2:
        a,b = result["arms"]["restart"],result["arms"]["peer"]
        if not math.isclose(a["unique_flops"], b["unique_flops"], rel_tol=1e-12):
            raise ValueError("the two arms performed different useful model FLOPs")
        gain = a["wall_seconds"]/b["wall_seconds"]-1
        result.update(status="complete", relative_effective_mfu_gain=gain,
                      target_met=gain >= .10, mfus_available=bool(c["peak"]))
    atomic(root / "result.json", result)
    (root / "result.txt").write_text(json.dumps(result, indent=2))
    return result


def validate_restart_source(source, current, code):
    """Validate old measurements and return the original read-only seed path."""
    original = json.loads((source / "manifest.json").read_text())
    matched_keys = (
        "data", "tokenizer", "local_compiler_cache", "peak", "tp", "pp", "ep", "edp", "gpus",
        "batch", "micro_batch", "seq", "start", "end", "cadence", "faults", "failed_rank", "seed",
        "model_profile", "heads", "query_groups", "expert_ffn", "layers", "hidden", "experts",
    )
    mismatches = [key for key in matched_keys if original.get(key) != current[key]]
    if mismatches:
        raise ValueError(f"Restart source differs in: {', '.join(mismatches)}")
    changes = subprocess.check_output(
        ["git", "-C", str(code), "diff", "--name-only", original["commit"], "--", "Megatron-LM", "src"],
        text=True,
    ).strip()
    if changes or current["source_sha256"] != original["source_sha256"]:
        raise ValueError("Training code differs from the Restart source")
    for name in ("mfu_pretrain.py", "mfu_runtime.py"):
        if original["experiment_sha256"][name] != current["experiment_sha256"][name]:
            raise ValueError(f"Training entrypoint differs from the Restart source: {name}")
    restart = read_arm(source, current, "restart")
    if restart is None:
        raise ValueError(f"Restart timing is missing under {source}")

    seed = Path(original["ckpt"]).resolve() / "seed"
    tracker = seed / "latest_checkpointed_iteration.txt"
    if tracker.read_text().strip() != str(current["start"]):
        raise ValueError(f"Seed checkpoint does not point to step {current['start']}: {tracker}")
    iteration = seed / f"iter_{current['start']:07d}"
    for tp in range(current["tp"]):
        for pp in range(current["pp"]):
            for ep in range(current["ep"]):
                shard = iteration / f"mp_rank_{tp:02d}_{pp:03d}_{ep:03d}" / "model_optim_rng.pt"
                if not shard.is_file() or not shard.stat().st_size:
                    raise ValueError(f"Missing or empty seed checkpoint shard: {shard}")
    return seed, restart


def peer_fault_env(c):
    # Restart observes the last committed step. Megatron's injector numbers the
    # upcoming step, so 391 and 591 represent the same boundaries as 390/590.
    plan = ";".join(f"{step + 1}:{c['failed_rank']}" for step in c["faults"])
    return {"MOEGAMBIT_FAULT_INJECT_PLAN": plan, "MOEGAMBIT_FAULT_INJECT_PLAN_MODE": "queue",
            "MOEGAMBIT_FAULT_ZERO_MEMORY": "1", "MOEGAMBIT_FAULT_MEMORY_FILL": "zero"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument("--summarize", type=Path)
    reports.add_argument("--summarize-realized-work", type=Path, metavar="RUN_DIR",
                         help="report actual credited work when Peer explicitly skipped scheduled fault iterations")
    parser.add_argument("--peer-from", type=Path, metavar="RUN_DIR",
                        help="reuse the validated Restart and seed from an earlier run; run only Peer")
    parser.add_argument("--skip-runtime-preflight", action="store_true",
                        help="skip the separate import probe; workers still load their dependencies")
    args=parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2)); return
    if args.summarize_realized_work:
        print(json.dumps(summarize(args.summarize_realized_work, realized_work=True), indent=2)); return
    c=config(); root=Path(c["root"]); ckpt=Path(c["ckpt"]); code=Path(c["code"])
    c["skip_runtime_preflight"] = args.skip_runtime_preflight
    source = args.peer_from.resolve() if args.peer_from else None
    if source == root.resolve():
        raise RunAlreadyStarted("Use a new SUITE_ID and output directory for the Peer retry")
    if args.dry_run:
        print(json.dumps(c, indent=2))
        if source:
            original = json.loads((source / "manifest.json").read_text())
            print(training_command(c, root / "preview", len(c["faults"]) + 2,
                                   Path(original["ckpt"]) / "seed", ckpt / "peer", c["end"], "peer"))
            print(peer_fault_env(c))
        else:
            print(training_command(c, root / "preview", 0, None, ckpt / "seed", c["start"], "seed"))
        return
    root.mkdir(parents=True, exist_ok=True); ckpt.mkdir(parents=True, exist_ok=True)
    lock=(root / f"node_{c['node']}.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RunAlreadyStarted(f"Node {c['node']} already has a launcher for {root}") from exc
    if (root / f"started.node_{c['node']}.json").exists():
        raise RunAlreadyStarted("RUN_ID already used: choose a new RUN_ID")
    if not (code / "src/moegambit/adapters/megatron/native_hooks.py").exists():
        raise ValueError("CODE_DIR must point to the current public MoEGambit repository, not an old bsr-only runner")
    if (ckpt/"seed/latest_checkpointed_iteration.txt").exists():
        raise ValueError("CKPT_ROOT already contains a seed; choose a new RUN_ID/CKPT_ROOT")
    if c["layers"] % 4 or c["experts"] % 4: raise ValueError("layers/experts incompatible with PP4/EP4")
    if c["port"] > 65528: raise ValueError("need seven free consecutive master ports")
    commit=subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    fingerprints={str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  [code / "Megatron-LM/megatron/training/training.py", code / "src/moegambit/adapters/megatron/native_hooks.py"]}
    agreed={k:v for k,v in c.items() if k != "node"}; agreed.update(commit=commit, source_sha256=fingerprints)
    agreed["experiment_sha256"]={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ("mfu64.py", "mfu_pretrain.py", "mfu_runtime.py")}
    seed_checkpoint = ckpt / "seed"
    if source:
        seed_checkpoint, restart = validate_restart_source(source, agreed, code)
        if ckpt.resolve() == seed_checkpoint.parent:
            raise RunAlreadyStarted("Use a new CKPT_ROOT for the Peer retry")
        agreed["restart_source"] = str(source)
        agreed["seed_checkpoint"] = str(seed_checkpoint)
        print(f"[mfu64] reusing Restart ({restart['wall_seconds']:.1f} s) from {source}; "
              f"seed={seed_checkpoint}", flush=True)
    deadline = time.monotonic() + c["budget_s"] if c["budget_s"] else None
    env=os.environ.copy()
    # Do not inherit fault plans or quality-splice variables from older experiments.
    for key in list(env):
        if key.startswith(("BSR_", "FSE_QUALITY_", "CRASH_", "MOEGAMBIT_FAULT_")): env.pop(key)
    env.update(CODE_DIR=str(code), PYTHONPATH=f"{code}/src:{code}/Megatron-LM:"+env.get("PYTHONPATH",""),
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_DEVICE_MAX_CONNECTIONS="1", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", NCCL_DEBUG="WARN")
    if args.skip_runtime_preflight:
        print(f"[mfu64] node={c['node']} skipping standalone runtime preflight", flush=True)
    else:
        preflight_log = root / f"runtime_preflight.node_{c['node']}.log"
        with preflight_log.open("w") as output:
            try:
                preflight = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).with_name("mfu_runtime.py"))],
                    cwd=code, env=env, stdout=output, stderr=subprocess.STDOUT,
                    timeout=120 if deadline is None else max(1, min(120, deadline - time.monotonic())),
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"Runtime import check timed out. See {preflight_log}") from exc
        if preflight.returncode:
            raise PhaseFailed("runtime preflight", preflight.returncode, preflight_log)
    atomic(root / f"started.node_{c['node']}.json", agreed)
    def wait(paths):
        while not all(p.exists() for p in paths):
            check_node_failures(root)
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("experiment wall budget exhausted")
            time.sleep(.25)
        check_node_failures(root)
    wait([root / f"started.node_{i}.json" for i in range(8)])
    for i in range(8):
        if json.loads((root / f"started.node_{i}.json").read_text()) != agreed:
            raise ValueError(f"node {i} configuration/source differs")
    if c["node"] == 0: atomic(root / "manifest.json", agreed)
    def phase(name, index, arm, stop, fault, load, save):
        folder=root / name; folder.mkdir(parents=True, exist_ok=True)
        atomic(folder / f"ready.node_{c['node']}.json", {"ready": True})
        wait([folder / f"ready.node_{i}.json" for i in range(8)])
        command=training_command(c,folder,index,load,save,stop,arm)
        worker_env={**env,"MFU_PHASE_DIR":str(folder),"MFU_ARM":arm}
        if arm == "restart" and fault:
            worker_env.update(CRASH_AT_STEP=str(fault), CRASH_INTERVAL="0", CRASH_RANK=str(c["failed_rank"]))
        if arm == "peer":
            fault_env = peer_fault_env(c)
            worker_env.update(fault_env)
            atomic(folder / f"fault_plan.node_{c['node']}.json", fault_env)
        atomic(folder / f"command.node_{c['node']}.json", command)
        node_log = folder / f"node_{c['node']}.log"
        print(f"[mfu64] node={c['node']} start {name}; log={node_log}", flush=True)
        with node_log.open("w") as output:
            process=subprocess.Popen(command,cwd=code,env=worker_env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while process.poll() is None:
                    if deadline is not None and time.monotonic() > deadline:
                        raise TimeoutError("experiment wall budget exhausted")
                    check_node_failures(root)
                    time.sleep(.5)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); process.wait()
        rc=process.returncode
        # The restart baseline must really exit at the scheduled boundary;
        # arbitrary OOM/NCCL errors are not accepted as planned failures.
        if fault:
            logs="\n".join(p.read_text(errors="replace") for p in (folder / "torchrun").rglob("stdout.log"))
            if rc == 0 or f"step={fault}" not in logs or "[CRASH INJECT" not in logs:
                raise RuntimeError(f"{name}: not a verified scheduled restart; inspect worker logs")
        elif rc != 0:
            check_node_failures(root)
            raise PhaseFailed(name, rc, node_log)
        atomic(folder / f"done.node_{c['node']}.json", {"returncode":rc})
        wait([folder / f"done.node_{i}.json" for i in range(8)])
        print(f"[mfu64] finished {name}",flush=True)
    try:
        if not source:
            phase("seed",0,"seed",c["start"],None,None,seed_checkpoint)
            wait([seed_checkpoint / "latest_checkpointed_iteration.txt"])
        for arm in (("peer",) if source else ("restart", "peer")):
            begin=time.monotonic()
            if arm == "restart":
                for generation,fault in enumerate([*c["faults"], None]):
                    load=ckpt/"seed" if generation==0 else ckpt/"restart"
                    phase(f"restart/gen_{generation}",generation+1,arm,c["end"],fault,load,ckpt/"restart")
            else: phase("peer/gen_0",len(c["faults"]) + 2,arm,c["end"],None,seed_checkpoint,ckpt/"peer")
            if c["node"]==0: atomic(root/arm/"timing.json",{"wall_seconds":time.monotonic()-begin})
        if c["node"]==0:
            print(json.dumps(summarize(root),indent=2),flush=True)
            atomic(root/"COMPLETE.json",{"complete":True})
    except BaseException:
        if c["node"]==0:
            try: summarize(root)
            except Exception: pass
        raise


if __name__ == "__main__":
    try: main()
    except RunAlreadyStarted as exc:
        sys.exit(str(exc))
    except BaseException as exc:
        if not {"--dry-run", "--summarize", "--summarize-realized-work"}.intersection(sys.argv):
            try:
                path=Path(os.environ.get("LOG_DIR","/personal/111result/mfu64"))/os.environ.get("RUN_ID","mfu64_edp2_01")
                write_node_failure(path, os.environ.get("NODE_RANK", "unknown"), exc)
            except Exception: pass
        raise
