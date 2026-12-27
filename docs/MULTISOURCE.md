# Experimental multi-source recovery

This branch ports the VMM allocator, keeper, CPU control and Megatron publication
hooks plus read-only detector and diagnosis helpers from hangckpt 806b491.
The upstream license is included in src/vmm_checkpoint/LICENSE. The base is
ShardMend 6fa7f40. DeepSpeed supports opt-in CPU staging via zero_replica_loader.

## Integration contract

1. A supervisor must isolate the failed owner and confirm the committed boundary.
   Detector findings are advisory. Do not read memory on a timeout alone.
2. Pass MultiSourcePolicy(inventory, provider=provider, mode="enforce") from
   moegambit.policy.multisource as the coordinator service policy. The trusted
   inventory callback takes RecoveryFacts and returns the agreed StateVersion and
   a complete list of Bundle objects. Group each weight with its master, moments
   and counters. Validate job, owner, generation, epoch and layout before offering
   LOCAL sources. LOCAL means a verified Keeper source in this integration.
3. Exact bundles use the PEER wire mode. Partial expert groups revert as a unit
   to the complete checkpoint. The risk provider receives proposed_sources and
   stale_identities in quality_context. Only use a provider calibrated for these
   mixtures. Missing evidence selects checkpoint restart or abort. Default mode
   is audit-only. No source may change after the plan freezes.
4. Register StagingResolver from moegambit.runtime.multisource with one CPU
   loader per locator. A loader maps identity-to-descriptor to identity-to-data.
   Register adapters.megatron.keeper.keeper_loader on the original owner host
   with an adapter-specific extract function and a fresh token per epoch.
   It requests one verified native shard over a local Unix socket and loads it
   on CPU. Use job-private trusted storage. Never deserialize untrusted files.
   A remote spare needs an explicit transport from the owner host.
5. Reads begin after quiescence and overlap group rebuild. Only the main thread
   can mutate model state or issue collectives. source_wait measures residual
   wait after rebuild. Its timeout cannot interrupt a running Python I/O call.
   Loaders must enforce deadlines and write only to epoch-private locations.
   A failed load invalidates the attempt. Let the supervisor restart the job.

## GPU validation

Build in a Linux CUDA training container from the repository root.

~~~bash
export PYTHONPATH="$PWD/src:$PWD/Megatron-LM:${PYTHONPATH:-}"
python3 -m vmm_checkpoint.build --output build/vmm_checkpoint.so
export MEGATRON_HANG_CHECKPOINT_DIR="/personal/111result/vmm/${RUN_ID:?}"
export MEGATRON_VMM_GENERATION="${RUN_ID}_${ATTEMPT:?}"
export MEGATRON_VMM_PIPELINE=1
~~~

Use the same unique generation across ranks. Replace the torchrun training
entry with `-m vmm_checkpoint.launch --library build/vmm_checkpoint.so Megatron-LM/pretrain_gpt.py`
and retain training flags. This activates publication only. Disable reruns and
optimizer-step parameter gather overlap. Keep optimizer saving enabled.
The current port requires a compatible FP32 master layout. Do not enable on
unverified auxiliary writer streams. Omit MEGATRON_HANG_CHECKPOINT_DIR and
use the original training entry to disable VMM.

Compare pipeline 0 and 1 on identical owner loss, verifying every recovered
tensor and the next update against a reference. Compare sequential loaders
against StagingResolver. Record materialization_seconds, pinned_staging_peak_bytes,
group_rebuild, source_wait, time to first committed update, and healthy step time.
Two regular pinned batches can coexist per Keeper (64 MiB each by default).
Oversized tensors are staged individually. Total CPU memory also includes the
materialized shard. Check failure during optimizer mutation, stale generation,
dead Keeper, and unavailable checkpoint before scaling beyond one node.

The bundled detector does not automatically terminate workers. The experiment
still needs a workload-specific inventory, native-to-catalog extraction and
supervisor wiring. No GPU recovery or speedup is implied by the CPU tests.

## Same-host memory transport

Set `memory=True` in `keeper_loader` on Linux to pass a memfd through the
existing Unix socket after owner exit and commit verification. This one-shot
transfer avoids shared storage but still uses GPU-to-host copies, serialization,
and a digest pass. Budget host RAM for both the snapshot and serialized bytes.
Use a fresh epoch after failure. The default file transport remains available.

The built-in Adam extractor supports the layouts described below. Register a
custom extractor for auxiliary state.
The supervisor can call `moegambit.detection.diagnosis.recovery_route` with
verified isolated ranks, device health and live Keepers. Its returned rank list
identifies eligible local sources only. Keep the full failed set for planning.

## Experimental device remap and supervision

Rebuild the native library after updating. Run the isolated GPU smoke test with
`PYTHONPATH=src python3 examples/vmm/check_remap.py` on a Linux CUDA host.
The test exits its own child after publication and verifies FP32, BF16 and a
strided view in a fresh context. Use a private job directory and the same GPU
visibility on both processes. Keep enough file descriptors for all VMM segments.

Set MEGATRON_VMM_REMAP=1 before launching the owner. Pass remap=(driver, device)
to keeper_loader. The replacement imports read-only allocation handles and makes
device-local copies. This requires extra GPU memory. The allocator does not
adopt the old pointers for training. StagingResolver runs this loader on the
calling thread while CPU reads run separately.

With native Adam and remap, the loader projects the validated manifest onto
the plan before importing allocations. The Keeper still transfers all file
descriptors. The receiver closes unneeded descriptors without mapping them.
A selected tensor may share a segment with unselected tensors, so mapped bytes
and copied bytes differ. Identical references are copied once. A requested BF16
parameter is derived from its FP32 master after copying. Pass stats={} to collect
D2D bytes, reference count and mapped segment sizes. Use selective=False for the
full path. Custom extractors always receive the full payload.

The supervisor checks the selected local owners against the original eligibility
list and rechecks device health and Keeper availability just before launch.
If another process has already stopped or completed when an exit is reported,
the supervisor returns investigate before trying to freeze unavailable ranks.

The extractor now also supports BF16 derived from FP32 masters and distributed
Adam slices named name@start:end (end exclusive). The target catalog must expose
the identical ranges, fp32_master, moments and step. It does not reshard or
reconstruct a whole parameter from a partial slice. DeepSpeed ZeRO 1/2 local
restore requires every configured namespace for the owner at the requested step.

control.supervisor.recover_once consumes one detector snapshot. A site adapter
must implement isolation, survivor freeze, health probes, assignment preparation,
replacement launch, survivor rebuild, first-step commit observation and terminal
restart/abort. Launch and rebuild run concurrently. All calls must have bounded
timeouts. Restart must fence any provisional replacements before resuming.
The default launcher does not install this adapter automatically.

## Validation suite

Run on one Linux host with Python 3.10+, PyTorch with CUDA MemPool and NCCL,
pytest, CUDA toolkit, C++17 and enough available GPU and host RAM. Set
CUDA_VISIBLE_DEVICES to the allocated devices. Run once per host, without torchrun.

    REJOIN=1 REPEATS=5 bash examples/vmm/run_validation.sh

Omit REJOIN on single-GPU hosts. Output is under
/personal/111result/moegambit_validation/$RUN_ID. Use a new ID for every run.
A successful suite creates PASSED. Missing summaries or markers indicate an
incomplete run. The harness removes its own temporary successful file exports.

The single-GPU benchmark uses a new owner per trial and deterministic AdamW
updates. Synthetic Megatron-style slice metadata exercises the extractor.
Repetition zero warms up each arm. The timer starts with a ready replacement
context and ends at synchronized device availability. It excludes process startup,
post-recovery correctness checks and the next update. Compare file vs memfd,
memfd vs pipeline (double buffering), remap vs batch (one stream fence per
payload). Peak torch bytes excludes imported VMM mappings. Timings do not
measure failure-free training overhead. Do not extrapolate to a cluster.

The validation script adds a matched comparison of subset_full and
subset_selective. Both batch device copies and time extraction of the same
requested slices, including BF16 conversion. SUBSET_COUNT defaults to one
eighth of COUNT rounded up. Use 0 to skip or COUNT for full coverage.
Both arms check the next update against deterministic AdamW. Each row in
bench/trials.jsonl reports copied and mapped bytes for device remap modes.
Compare subset speed only against subset_full in bench/summary.json.

The two-GPU test tears down the first NCCL group at a safe boundary before
abrupt owner exit. It checks the replacement and survivor both see the expected
second all-reduce result. Failure requests are reported as test failures.
This does not exercise a hung collective, production relaunch, DeepSpeed
training or distributed Megatron optimizer binding.

## Experimental transfer scheduling

Pass a coordinator-owned measure(identity, source) callback to MultiSourcePolicy.
Return moegambit.policy.transfer.Route(lane, setup_us, transfer_us) from a frozen
profile. Use one lane for sources sharing a bottleneck. Do not count a whole
shard read per tensor. Charge the shard read once as locator setup. Include
serialized main-thread work in the same lane. Missing profiles retain fixed
selection. The default policy has no profiler. The greedy estimate ignores
planning latency and contention across lanes. Validate against measured
time to first committed update before enabling for a workload.

Run the CPU-only synthetic example with PYTHONPATH=src python3 examples/vmm/bench_schedule.py.

## DeepSpeed ZeRO-1 and ZeRO-2

After isolating the owner, pin one committed snapshot per namespace until staging
finishes. Register a unique locator per owner, holder, group and recovery epoch.
Use the coordinator's expected version and transport generation. Pass the target
group's tensor and scalar references in manifest order.

```python
from moegambit.adapters.deepspeed.zero2 import zero_replica_loader
from moegambit.runtime.multisource import StagingResolver

loader = zero_replica_loader(snapshot=snapshot, version=committed, owner=owner,
    holder=holder, generation=generation, tensor_refs=tensors, scalar_refs=scalars)
resolver = StagingResolver({locator: loader})
```

Use MEMORY_REPLICA sources with the group's exact optimizer identities.
The loader verifies the complete layout and any supplied checksums, then
copies only the requested values into detached CPU storage. Keep live updates behind the existing recovery barrier.
This adapter does not remap CUDA allocations or support ZeRO-3.

### Selective host staging

For a snapshot with standard per-identity locators, bind all aliases of the
**same snapshot** to one loader instance. Register a separate loader per
snapshot. Never infer owner, holder or generation from an untrusted payload.
The following assumes a verified assignment, a frozen training boundary and
the optimizer generation convention used by `memory_replica_sources`.

```python
from moegambit.replication import memory_replica_sources

sources = memory_replica_sources(snapshot, recovery_epoch=committed.recovery_epoch)
resolver = StagingResolver({source.locator: loader for source in sources.values()})
```

The resolver groups only loaders that explicitly opt in. A generation, owner,
holder, identity or version mismatch invalidates the read. Protocol 2 checksums
cover entire tensor segments, including unrequested bytes. Selective copying
saves host allocations and copy traffic but does not reduce wire traffic or
checksum coverage. The supervisor must still validate the final recovery plan.

When a receiver publishes a snapshot to a reader, the next transfer targeting
that ring slot gets independent backing storage. Drop reader and loader
references promptly. Holding old snapshots indefinitely can exceed the ring
memory budget. An unexported slot is withdrawn before reuse, so a broken
transfer never exposes partly overwritten data under the previous step.

On CPU staging failure, the join reports the first observed error without
waiting for unrelated slow reads. Queued reads are cancelled. In-flight I/O
may continue and must use private destinations and its own deadline. No partial
result is passed to the state adapter. Recovery must fence the failed attempt
before retrying.

Run from the repository root with PyTorch installed:

```bash
PYTHONPATH=src python3 examples/deepspeed/bench_zero_staging.py --repeats 11
```

Each JSON line compares one full-group copy with one selective read of the
same checksummed snapshot. Both use a single batched loader invocation.
Copy bytes are computed from the synthetic tensor layout. Times include
resolution, thread dispatch, verification and materialization. One warm-up
per arm and correctness checks are excluded. The script checks all selected
values and the next AdamW update for the first selected bundle. It does not
time checkpoint capture, network transfer, CUDA, or distributed restart.

## Warm replacement and group rebuild

DeepSpeed's resident launcher uses the assignment scope to decide which ready
files to wait for. A rank replacement needs its assigned local worker. A node
replacement needs the entire local pool. A zero readiness timeout takes one
snapshot before falling back to cold launch. Each activation consumes the pool.
Only the selected process enters training for a single-rank assignment.
Unselected siblings are retired when the launcher observes that assignment.

In the Qwen3 MoE workload, the assigned logical rank determines pipeline stage
and expert shard. A different pipeline stage forces model reconstruction in the
warm process. Changing only the expert coordinate preserves compatible model
layers and discards the prefetched expert cache. Stopping prefetch closes the
publication gate before activation. A disk read can finish in the background
but cannot publish more layers after the gate closes.

From the repository root, run the CPU readiness benchmark:

```bash
PYTHONPATH=src python3 examples/deepspeed/bench_standby_ready.py --workers 8 --delay-ms 300 --repeats 11
```

This uses synthetic ready files and an inert process handle with the actual
agent activation method. Each arm has one warm-up. The script alternates arm
order and prints raw samples plus medians for all-ready and delayed-rank cases.
The timer ends at activation publication. It excludes polling by the worker,
GPU initialization, process-group rebuild, state loading and training.
For cluster measurements, compare the agent's ready_wait_s and
recovery_command_to_activate_s with time to the next global commit.

For Megatron selective group reuse, use the same code on all ranks and the
watcher. Retention checks c10d rank mappings and rejects active coalescing
before detaching groups. When ordinal barriers are enabled, groups larger
than 16 members carry a digest of the complete rank sequence. A conflicting
manifest, changed quorum or timed-out barrier cannot be repaired by retrying
the same ID. Start a fresh recovery epoch. Prearmed replacements also verify
the expected recovery epoch, process-group generation and replacement rank
before opening the rebuild store.

## Layer prefetch and expert restore checks

DeepSpeed's Qwen3 standby can read the next packed expert shard on a CPU
thread while the current layer is validated and copied into pinned memory.
The standby publishes validated layers in order. Activation closes publication
without waiting for an outstanding read. The loader consumes each cached layer
once and reads missing layers through the normal checkpoint path. It checks
file identity, size and modification time before reusing a prefetched layer.
Use immutable checkpoint tags. These checks detect file replacement but do
not authenticate content.

The hot-spare launcher defaults `MOEGAMBIT_STANDBY_LAYER_PIPELINE` to the
value of `MOEGAMBIT_STANDBY_PACKED_EXPERT_PIN_MEMORY` (normally 1).
Set it to 0 to use serial prefetch with the same cache and pinning settings.
The reader checks the next file against the remaining per-rank cache budget.
Allow extra host memory for deserialization and temporary pinning copies.
The cache budget limits retained tensor bytes. It does not cap process RSS.

Run these commands from the repository root. The CPU copy mode uses ordinary
host tensors. The pin mode requires CUDA. Use a checkpoint filesystem as the
temporary directory to measure the storage path used on your cluster.

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python3 examples/deepspeed/bench_layer_prefetch.py --stage cpu-copy --repeats 11
python3 examples/deepspeed/bench_layer_prefetch.py --stage none --repeats 11
# CUDA worker
out=/personal/111result/shardmend/layer_prefetch
mkdir -p "$out"
python3 examples/deepspeed/bench_layer_prefetch.py --stage pin --repeats 11 \
  --directory "$out" > "$out/pin.json" 2> "$out/pin.log"
```

The benchmark writes BF16 shards, warms up each mode once, alternates execution
order and compares every cached tensor with its file after timing. The JSON
ratio divides median serial time by median pipelined time. The timer covers
cache fill with a warm filesystem cache. For end-to-end recovery, measure the
time until the next committed training step separately.

On Megatron, the expert sidecar path checks model and optimizer identities,
wrapper and group coverage, master weights, Adam moments and existing tensor
slots before copying checkpoint tensors. A new attempt clears the previous
success marker so a failed retry cannot reuse it when loading the full
checkpoint. The normal recovery barrier still applies. The CPU regression
tests in `tests/unit/test_layer_recovery.py` exercise malformed final shards
and compare the next AdamW update with a reference optimizer.
