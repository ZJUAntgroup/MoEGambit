"""One freshly terminated owner per transport trial. Run on Linux with one GPU."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter

MODES = ("file", "memfd", "pipeline", "remap", "batch")
SUBSET = ("subset_full", "subset_selective")
BOUNDARY = dict(iteration=3)


def step(torch, params, opt, n):
    for i, p in enumerate(params):
        p.grad = torch.full_like(p, ((i + n) % 7 - 3) / 16)
    opt.step()
    opt.zero_grad(set_to_none=True)


def model(torch, count, width):
    params = [torch.full((width,), (i+1)/128, device="cuda", requires_grad=True)
              for i in range(count)]
    opt = torch.optim.AdamW(params, foreach=False)
    for n in range(3):
        step(torch, params, opt, n)
    return params, opt


def layout(args):
    specs = [(f"0.p{i}", (2*args.width,), "torch.bfloat16",
              [args.width, 2*args.width], (args.width,)) for i in range(args.count)]
    return [("dist", "AdamW", [specs])]


def owner(args, torch):
    from vmm_checkpoint.client import allocation_pool
    with allocation_pool(args.library, 0, ttl=240) as client:
        client.bind(args.root, 0, 1, 0)
        params, opt = model(torch, args.count, args.width)
        payload = dict(format="megatron-native-emergency-v1", rank=0, world_size=1,
                       boundary=BOUNDARY, boundary_state=dict(step=3), layout=layout(args),
                       optimizers=[dict(weights=[[p.detach() for p in params]], state=opt.state_dict())],
                       bf16=[p.bfloat16() for p in params])
        torch.cuda.synchronize()
        start = perf_counter()
        client.publish(payload)
        (args.root / "publish.json").write_text(json.dumps(perf_counter()-start))
        os._exit(73)


def trial(args, path, mode, torch, driver):
    from vmm_checkpoint.control import request_rank
    from vmm_checkpoint.remap import request_remap
    from moegambit.adapters.megatron.keeper import keeper_loader, native_adam_extract
    from moegambit.state.catalog import StateSource, StateSourceKind
    from moegambit.state.version import StateVersion
    path.mkdir()
    env = dict(os.environ, MEGATRON_VMM_GENERATION=path.name,
               MEGATRON_VMM_REMAP=str(int(mode in ("remap", "batch") + SUBSET)),
               MEGATRON_VMM_PIPELINE=str(int(mode == "pipeline")),
               MEGATRON_VMM_KEEPER_LOG_DIR=str(path))
    child = subprocess.run([sys.executable, __file__, "--child", "--root", str(path),
                            "--library", args.library, "--count", str(args.count),
                            "--width", str(args.width)], env=env, timeout=300)
    if child.returncode != 73:
        raise RuntimeError(f"owner exit {child.returncode}")
    os.environ["MEGATRON_VMM_BATCH_D2D"] = str(int(mode in ("batch",) + SUBSET))
    kwargs = dict(rank=0, generation=path.name, boundary=BOUNDARY, timeout=180)
    stats = {}
    count = args.subset_count if mode in SUBSET else args.count
    keys = [f"p{i}@{args.width}:{2*args.width}" for i in range(count)]
    slots = ("fp32_master", "exp_avg", "exp_avg_sq", "step")
    entries = [f"optimizer/{k}/{s}" for k in keys for s in slots]+["parameter/"+k for k in keys]
    if mode in SUBSET:
        src = StateSource(StateSourceKind.LOCAL, StateVersion(3), "local",
                          dict(rank=0, generation=path.name))
        sources = dict.fromkeys(entries, src)
        loader = keeper_loader(root=path, restart=0, token="trial", world_size=1,
                               layout=layout(args), remap=(driver, 0), stats=stats,
                               selective=mode == "subset_selective", **kwargs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    if mode in SUBSET:
        restored = loader(sources)
    elif mode in ("remap", "batch"):
        data = request_remap(path, 0, "trial", driver=driver, device=0, stats=stats, **kwargs)
    else:
        with request_rank(path, 0, "trial", memory=mode != "file", **kwargs) as stream:
            data = torch.load(stream, map_location="cpu", weights_only=False)
        for leaf in data["optimizers"]:
            leaf["weights"][0] = [p.cuda() for p in leaf["weights"][0]]
            for state in leaf["state"]["state"].values():
                for k in ("exp_avg", "exp_avg_sq"):
                    state[k] = state[k].cuda()
        data["bf16"] = [x.cuda() for x in data["bf16"]]
    torch.cuda.synchronize()
    seconds = perf_counter()-t
    peak = torch.cuda.max_memory_allocated()
    if mode not in SUBSET:
        if data["generation"] != path.name or data["boundary"] != BOUNDARY:
            raise ValueError("identity mismatch")
        restored = native_adam_extract(data, entries)
    ref, baseline = model(torch, count, args.width)
    params = [restored[f"optimizer/{k}/fp32_master"].requires_grad_() for k in keys]
    opt = torch.optim.AdamW(params, foreach=False)
    def equal(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for i, (k, p, r) in enumerate(zip(keys, params, ref)):
        equal(p, r)
        if mode not in SUBSET:
            equal(data["bf16"][i], r.bfloat16())
        equal(restored["parameter/"+k], r.bfloat16())
        for s in slots[1:]:
            v = restored[f"optimizer/{k}/{s}"]
            equal(v, baseline.state[r][s])
            opt.state[p][s] = v
    step(torch, params, opt, 3)
    step(torch, ref, baseline, 3)
    for p, r in zip(params, ref):
        equal(p, r)
        for s in slots[1:]:
            equal(opt.state[p][s], baseline.state[r][s])
    if mode == "file":
        (path/"restart_0/trial/local/0/rank_0.pt").unlink()
    return dict(mode=mode, seconds=seconds, peak_torch_bytes=peak, exact_next_update=True,
                requested=count, available=args.count, width=args.width, **stats,
                publish_s=json.loads((path/"publish.json").read_text()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--library", default="build/vmm_checkpoint.so")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--subset-count", type=int, default=0)
    parser.add_argument("--width", type=int, default=262144)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if min(args.count, args.width, args.repeats) < 1:
        parser.error("positive sizes and repeat count required")
    if not 0 <= args.subset_count <= args.count:
        parser.error("subset-count must be between zero and count")
    modes = MODES + SUBSET if args.subset_count else MODES
    if args.plan:
        print(modes, "trials including warmups", len(modes)*(args.repeats+1))
        return
    import torch
    from vmm_checkpoint.driver import Driver
    if args.child:
        owner(args, torch)
    args.root.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    driver = Driver(args.library)
    rng = random.Random(1234)
    times = {m: [] for m in modes}
    volumes = {m: [] for m in modes}
    with (args.root/"trials.jsonl").open("x") as out:
        for rep in range(args.repeats+1):
            for mode in rng.sample(modes, len(modes)):
                path = args.root/f"{rep}-{mode}"
                print("starting", path, flush=True)
                row = trial(args, path, mode, torch, driver)
                row.update(repetition=rep, warmup=rep == 0)
                print(json.dumps(row), file=out, flush=True)
                if rep:
                    times[mode].append(row["seconds"])
                    if "copied_bytes" in row:
                        volumes[mode].append((row["copied_bytes"], row["mapped_bytes"]))
    med = {k: statistics.median(v) for k,v in times.items()}
    summary = {}
    for k, v in med.items():
        base = "subset_full" if k in SUBSET else "file"
        result = dict(median_s=v, min_s=min(times[k]), max_s=max(times[k]))
        result["speedup_vs_" + base] = med[base]/v
        if volumes[k]:
            copied, mapped = zip(*volumes[k])
            result.update(median_copied_bytes=statistics.median(copied),
                          median_mapped_bytes=statistics.median(mapped))
        summary[k] = result
    (args.root/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
