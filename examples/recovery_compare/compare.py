"""Single controlled state loss in DDP. No process or network failures are injected."""
import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import time

BYTE = ("bytecheckpoint_ddp", "bytecheckpoint_async")
PEER = ("moegambit_peer", "moegambit_bucket", "moegambit_fused")
MODES = ("uninterrupted", "restart", "checkfreq_snapshot", "gemini_m2",
         *BYTE, *PEER)


def buddy(rank, world, local):
    """Gemini group placement (m=2), with one logical node per rank on one host."""
    if world < 2 or local < 1 or world % local or not 0 <= rank < world:
        raise ValueError("need a uniform topology with at least two ranks")
    stride = local if world > local else 1
    if (world // stride) % 2:
        raise ValueError("m=2 group placement needs an even number of nodes")
    return ((rank // stride) ^ 1) * stride + rank % stride


def transfer(blob, peer, group):
    """Symmetric exchange of two independently serialized rank snapshots on CPU."""
    data = torch.frombuffer(blob, dtype=torch.uint8)

    def exchange(src, dst):
        send = dist.isend(src, peer, group=group)
        dist.recv(dst, peer, group=group)
        send.wait()

    length = torch.empty(1, dtype=torch.long)
    exchange(torch.tensor([data.numel()]), length)
    other = torch.empty(int(length.item()), dtype=torch.uint8)
    exchange(data, other)
    return other


def write(snapshot, path):
    import torch
    with path.open("xb") as f:
        torch.save(snapshot, f)
        f.flush()
        os.fsync(f.fileno())


def digest(model, opt):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        for tensor in (p, *(opt.state[p][key] for key in ("exp_avg", "exp_avg_sq", "step"))):
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    h.update(repr(sorted(opt.state_dict()["param_groups"][0].items())).encode())
    return h.hexdigest()


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    dist.barrier()
    return time.perf_counter()


def new_model(torch, a, device):
    class TopOne(torch.nn.Module):
        """Replicated MoE with deterministic token dispatch and a learned gate."""
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(a.width, a.experts)
            self.experts = torch.nn.ModuleList(torch.nn.Sequential(
                torch.nn.Linear(a.width, a.width), torch.nn.Tanh(),
                torch.nn.Linear(a.width, a.width)) for _ in range(a.experts))

        def forward(self, x):
            weight, choice = self.router(x).softmax(-1).max(-1)
            indices = [torch.where(choice == i)[0] for i in range(a.experts)]
            # Empty subbatches retain all parameters in the DDP graph.
            values = torch.cat([expert(x[ids]) for expert, ids in zip(self.experts, indices)])
            return values[torch.cat(indices).argsort()] * weight[:, None]

    return TopOne().to(device)


def update(torch, a, model, opt, device, n, rank, world):
    # A step and rank identify the exact minibatch, including during replay.
    gen = torch.Generator().manual_seed(a.seed + n * world + rank)
    x = torch.randn(16, a.width, generator=gen).to(device)
    y = torch.randn(16, a.width, generator=gen).to(device)
    opt.zero_grad(set_to_none=True)
    loss = (model(x) - y).square().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def run(a, mode, folder, group, peer):
    from moegambit.adapters.base import StateSources
    from moegambit.adapters.generic_ddp import build_generic_ddp_adapter, peer_state_sources
    from moegambit.runtime.recovery_plan import RecoveryMode, RecoveryPlan
    if mode == "checkfreq_snapshot":
        from cf_checkpoint import CFCheckpoint
    if mode in BYTE:
        import bytecheckpoint as bcp
        if tuple(map(int, torch.__version__.split(".")[:2])) not in [(2,i) for i in range(1,6)]:
            raise ValueError("upstream ByteCheckpoint DDP load requires torch 2.1–2.5")

    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(a.seed)
    model = torch.nn.parallel.DistributedDataParallel(new_model(torch, a, device))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
    path = folder / "ddp.pt"

    def step(n):
        return update(torch, a, model, opt, device, n, rank, world)

    def snapshot():
        return dict(model=model.state_dict(), optimizer=opt.state_dict(), step=a.save)

    def load(payload):
        if payload["step"] != a.save:
            raise RuntimeError("wrong checkpoint iteration")
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])

    def erase():
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(float("nan"))
        opt.state.clear()

    saved = remote = pending = None
    with ThreadPoolExecutor(1) as executor:
        start = sync()
        for n in range(1, a.fault + 1):
            step(n)
            if n != a.save:
                continue
            before = sync()
            if mode in ("restart", *PEER) and rank == 0:
                write(snapshot(), path)
            elif mode == "checkfreq_snapshot" and rank == 0:
                cf = CFCheckpoint(model=model, optimizer=opt)
                if not cf._snapshot(0, {"step":n}):
                    raise RuntimeError("CheckFreq snapshot refused")
                if device.type == "cuda":
                    torch.cuda.synchronize()
                pending = executor.submit(write, cf.latest_snapshot, path)
            elif mode == "gemini_m2":
                buffer = io.BytesIO()
                torch.save(snapshot(), buffer)
                saved = buffer.getbuffer()
                pending = executor.submit(transfer, saved, peer, group)
            elif mode in BYTE:
                bcp.save(str(folder), dict(model=model, optimizer=opt, extra_state={"step":n}),
                         framework="ddp", global_steps=n, fast_saving=mode == BYTE[1])
            save_stall = sync() - before

        drain_start = sync()
        if pending is not None:
            remote = pending.result()
        if mode in BYTE and rank == 0:
            tracker = folder/"latest_checkpointed_iteration.txt"
            while not tracker.exists():
                if time.perf_counter() - drain_start > 120:
                    raise TimeoutError("ByteCheckpoint has not published the checkpoint")
                time.sleep(0.001)
            if int(tracker.read_text()) != a.save:
                raise ValueError("wrong published checkpoint")
        opt.zero_grad(set_to_none=True)
        fault_time = sync()
        if rank == a.failed and mode != "uninterrupted":
            erase()
            saved = remote = None
            if mode == "gemini_m2":
                del buffer, pending
        resume = a.save
        if mode == "uninterrupted":
            resume = a.fault
        elif mode in PEER:
            donor = (a.failed + 1) % world
            adapter = build_generic_ddp_adapter(model, opt, dist.get_backend(), rank, world,
                                                committed_step=a.fault,
                                                peer_bucket_bytes=a.bucket if mode in PEER[1:] else 0,
                                                batch_peer_options=mode == PEER[2])
            src = [peer_state_sources(adapter.state, donor) if rank == donor else None]
            dist.broadcast_object_list(src, src=donor, group=group)
            plan = RecoveryPlan(1, 1, (a.failed,), a.fault, RecoveryMode.PEER, state_sources=src[0])
            adapter.state.restore(plan, StateSources(src[0]))
            resume = a.fault
        elif mode == "gemini_m2":
            if peer == a.failed:
                dist.send(torch.tensor([remote.numel()]), a.failed, group=group)
                dist.send(remote, a.failed, group=group)
            if rank == a.failed:
                length = torch.empty(1, dtype=torch.long)
                dist.recv(length, peer, group=group)
                incoming = torch.empty(int(length.item()), dtype=torch.uint8)
                dist.recv(incoming, peer, group=group)
                saved = incoming.numpy()
            load(torch.load(io.BytesIO(saved), map_location="cpu", weights_only=True))
        elif mode in BYTE:
            ck = dict(model=model, optimizer=opt, extra_state={})
            bcp.load(str(folder / f"global_step_{a.save}"), ck, framework="ddp")
            if ck["extra_state"]["step"] != a.save:
                raise RuntimeError("ByteCheckpoint cursor mismatch")
        else:
            load(torch.load(path, map_location="cpu", weights_only=True))
        loaded = sync()
        for n in range(resume + 1, a.fault + 1):
            step(n)
        caught_up = sync()
        first_loss = step(a.fault + 1)
        first = sync()
        for n in range(a.fault + 2, a.end + 1):
            step(n)
        end = sync()
    result = dict(mode=mode, save_stall_s=save_stall, drain_s=fault_time-drain_start,
                  prefault_s=fault_time-start, restore_s=loaded-fault_time,
                  recovery_replay_s=caught_up-fault_time, first_commit_s=first-fault_time,
                  window_s=end-start, replay_steps=a.fault-resume,
                  first_loss=float(first_loss), digest=digest(model, opt))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--backend", choices=("gloo","nccl"), default="gloo")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    for name, default in dict(seed=1234, width=128, experts=4, save=3, fault=5, end=8,
                              repeats=3, failed=1, bucket=4*1024*1024).items():
        parser.add_argument("--"+name, type=int, default=default)
    a = parser.parse_args()
    if not (0 < a.save < a.fault < a.end and min(a.experts, a.width, a.repeats, a.bucket) > 0):
        parser.error("require positive width and repeats, and 0 < save < fault < end")
    if len(set(a.modes)) != len(a.modes):
        parser.error("duplicate mode")
    for required in ("uninterrupted", "restart"):
        if required not in a.modes:
            a.modes.append(required)
    global torch, dist, device
    import torch
    import torch.distributed as dist
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    peer = buddy(rank, world, local)
    if not 0 <= a.failed < world:
        parser.error("failed rank outside world")
    device = torch.device("cpu")
    if a.backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        os.environ["BYTECHECKPOINT_ENABLE_PINNED_MEM_D2H"] = "0"
    torch.set_num_threads(1)
    dist.init_process_group(a.backend)
    try:
        group = dist.new_group(backend="gloo")
        if rank == 0:
            a.root.mkdir(parents=True, exist_ok=False)
            config = dict(vars(a), world=world, local_world_size=local, torch=torch.__version__,
                          simulated_nodes=world == local)
            (a.root/"config.json").write_text(json.dumps(config, default=str, indent=2))
        dist.barrier()
        rng = random.Random(a.seed)
        rows = []
        for rep in range(a.repeats+1):
            batch = []
            for mode in rng.sample(a.modes, len(a.modes)):
                folder = a.root / f"{rep}-{mode}"
                if rank == 0:
                    folder.mkdir()
                dist.barrier()
                row = run(a, mode, folder, group, peer)
                row.update(repetition=rep, warmup=rep == 0)
                signatures = [None]*world
                dist.all_gather_object(signatures, (row["digest"],row["first_loss"]), group=group)
                if len({item[0] for item in signatures}) != 1:
                    raise RuntimeError(f"state diverged across ranks in {mode}")
                batch.append((row, signatures))
            reference = next(s for r,s in batch if r["mode"] == "uninterrupted")
            for row, signatures in batch:
                if signatures != reference:
                    raise RuntimeError(f"state or first loss differs from uninterrupted in {row['mode']}")
                if rank == 0:
                    with (a.root/"trials.jsonl").open("a") as f:
                        print(json.dumps(row), file=f)
                    if rep:
                        rows.append(row)
        if rank == 0:
            import statistics
            summary = {}
            for mode in a.modes:
                subset = [r for r in rows if r["mode"] == mode]
                summary[mode] = dict(repeats=len(subset), replay_steps=subset[0]["replay_steps"])
                for key in subset[0]:
                    if key.endswith("_s"):
                        values = [r[key] for r in subset]
                        summary[mode][key] = dict(median=statistics.median(values),
                                                  mean=statistics.mean(values),
                                                  sd=statistics.stdev(values) if len(values)>1 else None)
            print(json.dumps(summary, indent=2))
            (a.root/"summary.json").write_text(json.dumps(summary, indent=2))
            (a.root/"PASSED").touch()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
