# Controlled recovery comparison

The state-erasure experiment (run.sh) runs a replicated top-1 MoE with AdamW and one simulated
rank-state loss. Every rank has all experts. It exercises replicated recovery
and checkpoint replay. Use a separate expert-parallel experiment for EDP=1
and mixed-version quality. The second experiment below measures process
replacement and group rebuild on one host.

| Arm | Operation and scope |
| --- | --- |
| uninterrupted | Same data, same synchronization points, no checkpoint or state loss |
| restart | Rank 0 saves with torch.save and fsync. All ranks reload and replay |
| checkfreq_snapshot | [CheckFreq, FAST 2021](https://www.usenix.org/conference/fast21/presentation/mohan). Calls upstream CFCheckpoint._snapshot in manual mode. A worker thread persists and fsyncs the immutable snapshot. The harness implements load and deterministic cursor replay. Excludes adaptive frequency, DALI and the original background process |
| gemini_m2 | [Gemini, SOSP 2023](https://zhuangwang93.github.io/docs/Gemini_SOSP23.pdf), Algorithm 1, even-node group case with two CPU copies. Independently implemented. Each rank sends its snapshot to the corresponding rank on the paired node over Gloo in the background. One simulated rank loses CPU and model state. The partner returns its copy, survivors reload locally and everyone replays. Excludes remote durable tier, mixed placement, traffic scheduler and correlated node losses |
| bytecheckpoint_ddp / bytecheckpoint_async | [ByteCheckpoint, NSDI 2025](https://www.usenix.org/conference/nsdi25/presentation/wan-borui). Upstream DDP save and load with fast_saving off / on. Both wait for the published step before injection. Same topology throughout |
| moegambit_peer / moegambit_bucket | Both write the same fallback as restart. Restore through the Generic DDP adapter from a current replica, with individual broadcasts / bounded buckets. This measures the state-transfer path only |
| moegambit_fused | Adds a bounded optimizer-option message per donor to tensor buckets. Oversized batches fall back to individual options. Enable with `batch_peer_options=True` and set `peer_bucket_bytes` on every Generic DDP worker |

## Setup

Use a separate Python 3.11 environment with PyTorch 2.5.1 and a CUDA build
matching the cluster. ByteCheckpoint's pinned DDP loader supports 2.1 through
2.5. Leave the production Megatron environment intact. On a host with network
access, prepare the two upstream source trees once. All nodes need the same
DEPS directory and shared /personal mount. Upstream source stays outside this
repository. The preparation script checks both versioned archives.

    export DEPS=/zds/moegambit_compare_deps
    bash examples/recovery_compare/prepare.sh
    python3 -m pip install 'numpy<2' -r "$DEPS"/ByteCheckpoint-*/requirements.txt

For one host with two GPUs (logical pairs only):

    RUN_ID=mg_pair_01 bash examples/recovery_compare/run.sh --repeats 5 --width 512

For eight hosts of eight GPUs each, set MASTER_ADDR to node 0's current
address and NODE_RANK to 0 through 7 on the corresponding hosts. Run the
same command once on each host. Set the interface for Gloo if necessary.

    export NNODES=8 NPROC_PER_NODE=8 MASTER_PORT=20680 RUN_ID=mg_compare_64_01
    bash examples/recovery_compare/run.sh --width 512 --experts 8 \
        --save 20 --fault 40 --end 50 --failed 1 --repeats 5

The shared output is /personal/111result/moegambit_compare/$RUN_ID/run.
Use a fresh RUN_ID. Budget disk space for every repetition, including warmup.
To omit ByteCheckpoint in a newer PyTorch environment pass
`--modes checkfreq_snapshot gemini_m2 moegambit_peer moegambit_bucket moegambit_fused`.
Restart and uninterrupted always run. CPU validation uses BACKEND=gloo.

## Measurement

Each repetition randomizes arm order with a fixed seed. Repetition zero is
excluded. The synthetic minibatch is a function of seed, step and rank.
At a committed boundary the target's parameters are overwritten with NaNs
and its AdamW state is cleared. Workers stay alive. The first post-fault
loss on every rank and final parameters, optimizer slots, counters and
group options must match uninterrupted training exactly. A mismatch fails
the run. This test has no stochastic layers or dynamic scheduler.

Rank 0 records synchronized wall time in seconds. save_stall_s measures the
foreground save. drain_s includes any pending publication and a barrier before
the simulated fault. restore_s starts at state loss. recovery_replay_s ends at
the original step. first_commit_s continues through the next update. window_s
includes the entire training window. These intervals overlap. Check
config.json, trials.jsonl, summary.json (median, mean, sample SD) and PASSED.
Use the same fault, save, endpoint, bucket size, topology and software across
arms. The in-memory arm has weaker durability than the file-backed arms.
Do not infer production GPU speedups from the small CPU run.

## Process exit and replacement

Run once per host, outside torchrun, with PyTorch exposing DDP
`init_sync=False` (tested with 2.11 on CPU). This benchmark uses a self-contained
synthetic workload and needs no external checkpoints or upstream packages.

    # Two training GPUs and a third GPU reserved for the replacement.
    RUN_ID=mg_spare_01 bash examples/recovery_compare/run_failstop.sh \
        --failed 1 --interval 20 --fault 39 --end 45 --width 512 --repeats 5

    # Two GPUs, no spare GPU. Compare all paths after cold process creation.
    # Requires Linux, CUDA toolkit, C++17 compiler and VMM-capable GPUs.
    VMM=1 RUN_ID=mg_local_01 bash examples/recovery_compare/run_failstop.sh \
        --failed 1 --interval 20 --fault 39 --end 45 --width 512 --repeats 5

    # Portable controller smoke test, without VMM.
    BACKEND=gloo RUN_ID=mg_cpu_01 bash examples/recovery_compare/run_failstop.sh \
        --same-device --failed 0 --interval 1 --fault 10 --end 12 --repeats 1

The supervisor waits for the selected training process to exit with code 73 at
a synchronized commit, confirms its death and assigns its logical rank to a new
process. The survivor stays alive. Both form a new WORLD and DDP reducer. All
arms write full checkpoints on the same schedule. Set either `--save S` for a
single write or `--interval I` for periodic writes. At fault step F the latter
replays F mod I steps on checkpoint recovery, including zero when I divides F.
No timeouts for detecting a hang or failures during collectives are modeled.
An NCCL watchdog abort on an unsupported stack is a failed experiment.

| Resource budget | Arm | Replacement action |
|---|---|---|
| Third GPU | cold_checkpoint | Launch after confirmed exit, both ranks reload and replay |
| Third GPU | warm_checkpoint | Warm an unassigned process with one local shadow update, discard its state, then assign a rank on failure. Both ranks reload and replay |
| Third GPU | warm_peer / warm_fused | Same prewarm and group rebuild. Transfer the survivor's current state using buckets, without / with batched scalar options |
| Same GPU | cold_checkpoint / cold_fused | Launch on the original device and compare rollback with current peer transfer |
| Same GPU with VMM | cold_memfd / cold_vmm | Recover the exited process's committed state via host memory or a read-only GPU mapping and batched device copies |

The warm checkpoint arm reproduces the general standby and rollback mechanisms
for unexpected failures in [TrainMover](https://www.usenix.org/conference/osdi26/presentation/lao)
([design](https://arxiv.org/pdf/2412.12636)). It uses stock PyTorch group rebuild.
The original incremental communication-library changes, multi-role pipeline warmup
and planned migration are outside this experiment. Label this baseline
**prewarmed checkpoint restart**, not a measurement of TrainMover itself.

The VMM run instruments the selected owner up to the injected failure. It
invalidates its retained state before each step and publishes the synchronized
model and AdamW state after each step. Both local transports require a healthy
device and independent Keeper. This is a single-repair test. It excludes ongoing
protection of all ranks after replacement. The local mapping path still copies
into writable tensors. See [transport breakdown](../vmm/benchmark.py) for
a separate comparison of selective versus full imports.

## Interpreting the results

The launcher writes launcher.log, report.md and run/ under
`/personal/111result/moegambit_compare/$RUN_ID`. The report also works on the
state-erasure experiment. Run after all workers finish.

    python3 examples/recovery_compare/report.py /personal/111result/moegambit_compare/mg_spare_01/run

The process test records a fresh process set per trial in random arm order.
It verifies the first new loss on each logical rank and the final state digest
against an uninterrupted run. The JSONL includes confirmation, switch readiness,
group join, restore, replay and the next new step. Recovery starts immediately
before exit. Window timing starts after initial DDP setup and ends at the same
committed step, including scheduled writes and recovery. Prewarming is separate
(`warmup_s`). Include idle reservations when reporting GPU-hours. Summary values
are medians across repetitions. The report prints nearest-rank p95 starting at
20 trials. Do not sum medians or compare different experiments as matched pairs.

### Comparison plan

1. Hold the topology, storage, optimizer, data order, endpoint and failure trace
   fixed. Repeat across ranks 0 and 1 and gaps 0, 1, half an interval and
   one step before the next checkpoint. Keep the no-replay cases.
2. Compare the same checkpoint cadence first. Tune cadence on a separate trace
   per method and freeze it before testing. Report time through the first new
   commit, total window, GPU-hours and the time split across recovery stages.
3. Use the state-erasure harness for save stalls and publication waits. Measure
   failure-free throughput on long runs separately. Report checkpoint bytes,
   host memory, peak device memory, network traffic and retained-state coverage.
   Classify process exit, device loss and node loss separately.
4. For unique expert shards use [the Megatron PEC port](../moc_system/README.md)
   and an aligned EDP=1 workload. Compare conditional Hybrid, forced Hybrid and
   full restart on identical sampled faults. Measure validation loss at matching
   committed steps and count rejections, unsafe admissions and run violations
   separately. Replicated DDP tests cannot evaluate this quality trade-off.
