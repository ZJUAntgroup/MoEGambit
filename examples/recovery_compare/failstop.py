"""One-host fail-stop comparison. Only the injected worker exits abruptly."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import time
from datetime import timedelta

from compare import digest, new_model, update, write

ARMS = ("cold_checkpoint", "warm_checkpoint", "warm_peer", "warm_fused")


def setup(a, slot):
    import torch
    torch.set_num_threads(1)
    if a.backend == "nccl":
        torch.cuda.set_device(slot)
        device = torch.device("cuda", slot)
    else:
        device = torch.device("cpu")
    torch.manual_seed(a.seed)
    bare = new_model(torch, a, device)
    opt = torch.optim.AdamW(bare.parameters(), lr=0.001, foreach=False)
    return torch, device, bare, opt


def fence(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    torch.distributed.barrier(device_ids=[device.index] if device.type == "cuda" else None)
    return time.monotonic()


def join(a, torch, rank, folder, phase, bare):
    torch.distributed.init_process_group(
        a.backend, rank=rank, world_size=2, init_method=(folder/phase).as_uri(),
        timeout=timedelta(seconds=60))
    return torch.nn.parallel.DistributedDataParallel(bare, init_sync=phase == "initial")


def receive(pipe, timeout=120):
    if not pipe.poll(timeout):
        raise TimeoutError("worker control deadline")
    return pipe.recv()


def worker(a, folder, arm, slot, pipe):
    if slot == a.failed and arm in ("cold_vmm", "cold_memfd"):
        from vmm_checkpoint.client import allocation_pool
        os.environ.update(MEGATRON_VMM_GENERATION=folder.name, MEGATRON_VMM_REMAP="1",
                          MEGATRON_VMM_KEEPER_LOG_DIR=str(folder))
        with allocation_pool(a.library, slot, ttl=240) as keeper:
            keeper.bind(folder, slot, 2, 0)
            train(a, folder, arm, slot, pipe, keeper)
    else:
        train(a, folder, arm, slot, pipe)


def local_state(a, folder, arm, torch, device, stats):
    identity = dict(rank=a.failed, generation=folder.name, boundary=dict(iteration=a.fault))
    if arm == "cold_memfd":
        from vmm_checkpoint.control import request_rank
        with request_rank(folder, 0, "recover", memory=True, **identity) as stream:
            data = torch.load(stream, map_location="cpu", weights_only=True)
    else:
        from vmm_checkpoint.driver import Driver
        from vmm_checkpoint.remap import request_remap
        os.environ["MEGATRON_VMM_BATCH_D2D"] = "1"
        data = request_remap(folder, 0, "recover", driver=Driver(a.library),
                             device=device.index, stats=stats, **identity)
    if (any(data[k] != v for k, v in identity.items()) or data["world_size"] != 2
            or data["format"] != "megatron-native-emergency-v1"):
        raise RuntimeError("wrong retained state")
    return data


def train(a, folder, arm, slot, pipe, keeper=None):
    from moegambit.adapters.base import StateSources
    from moegambit.adapters.generic_ddp import build_generic_ddp_adapter, peer_state_sources
    from moegambit.runtime.recovery_plan import RecoveryPlan, RecoveryMode
    physical = a.failed if a.same_device and slot == 2 else slot
    torch, device, bare, opt = setup(a, physical)
    stats = {}
    dist = torch.distributed
    path = folder/"state.pt"

    def checkpoint(n):
        if rank == 0:
            tmp = folder/"state.partial"
            write(dict(model=bare.state_dict(), optimizer=opt.state_dict(), step=n), tmp)
            os.replace(tmp, path)
        fence(torch, device)

    if slot == 2:
        if arm.startswith("warm"):
            # This process has no rank, no process group and no training data.
            # Discard the whole shadow model, including the optimizer step.
            if dist.is_initialized():
                raise RuntimeError("standby already joined")
            update(torch, a, bare, opt, device, 0, 0, 1)
            del opt, bare
            torch, device, bare, opt = setup(a, slot)
            if device.type == "cuda":
                torch.cuda.synchronize()
        pipe.send("ready")
        rank = receive(pipe)
        if rank not in (0, 1):
            raise ValueError("standby assignment")
    else:
        rank = slot
        ddp = join(a, torch, rank, folder, "initial", bare)
        start = fence(torch, device)
        stop = a.end if arm == "uninterrupted" else a.fault
        for n in range(1, stop+1):
            if keeper:
                keeper.invalidate()
            loss = update(torch, a, ddp, opt, device, n, rank, 2)
            if keeper:
                torch.cuda.synchronize(device)
                keeper.publish(dict(format="megatron-native-emergency-v1", rank=rank, world_size=2,
                                    boundary=dict(iteration=n), model=bare.state_dict(),
                                    optimizer=opt.state_dict()))
            if n == a.fault+1:
                first_loss = loss
            if arm != "uninterrupted" and (n % a.interval == 0 if a.interval else n == a.save):
                checkpoint(n)
        fence(torch, device)
        if arm == "uninterrupted":
            pipe.send(dict(rank=rank, digest=digest(bare, opt), loss=float(first_loss)))
            dist.destroy_process_group()
            return
        if rank == a.failed:
            pipe.send(time.monotonic())
            os._exit(73)
        if receive(pipe) != "switch":
            raise RuntimeError("missing switch command")
        opt.zero_grad(set_to_none=True)
        cleanup = getattr(ddp, "_remove_autograd_hooks", None)
        if callable(cleanup):
            cleanup()
        del ddp
        dist.destroy_process_group()

    ready = time.monotonic()
    ddp = join(a, torch, rank, folder, "replacement", bare)
    joined = fence(torch, device)
    if arm.endswith("checkpoint"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["step"] != a.save:
            raise RuntimeError("checkpoint step mismatch")
        bare.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        del data
        resume = a.save
    elif arm in ("cold_vmm", "cold_memfd"):
        if slot == 2:
            data = local_state(a, folder, arm, torch, device, stats)
            bare.load_state_dict(data["model"])
            opt.load_state_dict(data["optimizer"])
            del data
        resume = a.fault
    else:
        donor = 1-a.failed
        adapter = build_generic_ddp_adapter(ddp, opt, a.backend, rank, 2,
            committed_step=a.fault, peer_bucket_bytes=a.bucket, batch_peer_options=arm.endswith("_fused"))
        src = [peer_state_sources(adapter.state, donor) if rank == donor else None]
        dist.broadcast_object_list(src, src=donor)
        plan = RecoveryPlan(1, 1, (a.failed,), a.fault, RecoveryMode.PEER, state_sources=src[0])
        adapter.state.restore(plan, StateSources(src[0]))
        resume = a.fault
    loaded = fence(torch, device)
    for n in range(resume+1, a.fault+1):
        update(torch, a, ddp, opt, device, n, rank, 2)
    caught = fence(torch, device)
    first_loss = update(torch, a, ddp, opt, device, a.fault+1, rank, 2)
    if a.interval and (a.fault+1) % a.interval == 0:
        checkpoint(a.fault+1)
    first = fence(torch, device)
    for n in range(a.fault+2, a.end+1):
        update(torch, a, ddp, opt, device, n, rank, 2)
        if a.interval and n % a.interval == 0:
            checkpoint(n)
    end = fence(torch, device)
    pipe.send(dict(rank=rank, digest=digest(bare, opt), loss=float(first_loss),
                   ready=ready, joined=joined, loaded=loaded, caught=caught, first=first, end=end,
                   stats=stats, start=start if slot != 2 else None))
    dist.destroy_process_group()


def trial(ctx, a, folder, arm, reference=None):
    folder.mkdir()
    jobs, pipes = {}, {}

    def launch(slot):
        pipes[slot], remote = ctx.Pipe()
        jobs[slot] = ctx.Process(target=worker, args=(a, folder, arm, slot, remote))
        jobs[slot].start()
        remote.close()

    def standby():
        t = time.monotonic()
        launch(2)
        if receive(pipes[2]) != "ready":
            raise RuntimeError("missing standby readiness")
        return time.monotonic()-t

    try:
        warm = standby() if arm.startswith("warm") else 0.
        launch(0)
        launch(1)
        if reference is None:
            slots = (0, 1)
        else:
            fault = receive(pipes[a.failed])
            jobs[a.failed].join(60)
            if jobs[a.failed].exitcode != 73:
                raise RuntimeError("unconfirmed exit")
            confirmed = time.monotonic()
            slots = (1-a.failed, 2)
            pipes[slots[0]].send("switch")
            if arm.startswith("cold_"):
                standby()
            pipes[2].send(a.failed)
        rows = [receive(pipes[i]) for i in slots]
        for i in slots:
            jobs[i].join(60)
            if jobs[i].exitcode != 0:
                raise RuntimeError(f"worker {i} failed to exit cleanly")
        values = {r["rank"]:(r["digest"],r["loss"]) for r in rows}
        if set(values) != {0, 1} or values[0][0] != values[1][0]:
            raise RuntimeError("rank disagreement")
        if reference is None:
            return values
        if values != reference:
            raise RuntimeError(f"{arm} differs from uninterrupted training")
        # All timestamps are from the same host's monotonic clock.
        t = {k:max(r[k] for r in rows) for k in ("ready","joined","loaded","caught","first","end")}
        return dict(arm=arm, failed=a.failed, warmup_s=warm, confirm_s=confirmed-fault,
                    switch_ready_s=t["ready"]-confirmed, join_s=t["joined"]-t["ready"],
                    restore_s=t["loaded"]-t["joined"], replay_s=t["caught"]-t["loaded"],
                    recovery_replay_s=t["caught"]-fault, new_step_s=t["first"]-t["caught"],
                    writes=a.end//a.interval if a.interval else 1,
                    to_first_commit_s=t["first"]-fault, window_s=t["end"]-rows[0]["start"],
                    replay_steps=a.fault-a.save if arm.endswith("checkpoint") else 0,
                    transfer=rows[1]["stats"], exact=True, digest=values[0][0], checkpoint_bytes=(folder/"state.pt").stat().st_size)
    finally:
        for job in jobs.values():
            if job.is_alive():
                job.terminate()
            job.join(5)
            if job.is_alive():
                job.kill()
                job.join()
        for pipe in pipes.values():
            pipe.close()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backend", choices=["nccl", "gloo"], default="gloo")
    parser.add_argument("--same-device", action="store_true",
                        help="launch the replacement on the failed worker device after exit")
    parser.add_argument("--library", help="optional VMM allocator for same-device NCCL runs")
    parser.add_argument("--failed", type=int, choices=[0,1], default=1)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--save", type=int, default=3, help="one checkpoint at this step")
    schedule.add_argument("--interval", type=int, help="checkpoint every N steps throughout")
    for k,v in dict(seed=1234, width=128, experts=4, fault=23, end=26,
                    bucket=4194304, repeats=3).items():
        parser.add_argument("--"+k, type=int, default=v)
    a = parser.parse_args()
    if a.interval is not None:
        if not 1 <= a.interval <= a.fault:
            parser.error("interval must be positive and no larger than fault step")
        a.save = a.fault // a.interval * a.interval
    if not 0 < a.save <= a.fault < a.end or min(a.width, a.experts, a.bucket, a.repeats) < 1:
        parser.error("require positive sizes and 0 < save <= fault < end")
    import inspect
    import torch
    if "init_sync" not in inspect.signature(torch.nn.parallel.DistributedDataParallel).parameters:
        parser.error("requires PyTorch >=2.7 with init_sync=False")
    a.arms = ("cold_checkpoint", "cold_fused") if a.same_device else ARMS
    if a.library:
        if not a.same_device or a.backend != "nccl" or not Path(a.library).is_file():
            parser.error("VMM needs --same-device, NCCL and a built allocator")
        a.arms += ("cold_memfd", "cold_vmm")
    if a.backend == "nccl" and torch.cuda.device_count() < (2 if a.same_device else 3):
        parser.error("need two GPUs for same-device or three for standby trials")
    if a.backend == "nccl":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    a.root = a.root.resolve()
    a.root.mkdir(parents=True, exist_ok=False)
    (a.root/"config.json").write_text(json.dumps(dict(vars(a), torch=torch.__version__),default=str))
    ctx = torch.multiprocessing.get_context("spawn")
    ref = trial(ctx, a, a.root/"reference", "uninterrupted")
    rng = random.Random(a.seed)
    rows = []
    with (a.root/"trials.jsonl").open("x") as out:
        for rep in range(a.repeats):
            for arm in rng.sample(a.arms, len(a.arms)):
                row = trial(ctx, a, a.root/f"{rep}-{arm}", arm, ref)
                row["rep"] = rep
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
                print(arm, rep, row["to_first_commit_s"], flush=True)
    summary = {arm:{k:statistics.median(r[k] for r in rows if r["arm"] == arm)
                    for k in rows[0] if k.endswith("_s")} for arm in a.arms}
    (a.root/"summary.json").write_text(json.dumps(summary, indent=2))
    (a.root/"PASSED").touch()


if __name__ == "__main__":
    main()
