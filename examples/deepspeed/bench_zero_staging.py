"""CPU microbenchmark. Compare staging for one checksummed ZeRO-style group."""
import argparse
import json
import statistics
import time
from types import SimpleNamespace

import torch

from moegambit.adapters.deepspeed.zero2 import zero_replica_loader
from moegambit.replication import (
    OptimizerScalarRef, OptimizerTensorRef, apply_optimizer_snapshot,
    capture_optimizer_snapshot, memory_replica_sources,
)
from moegambit.runtime.multisource import StagingResolver, stage


def next_update(data):
    weight = torch.nn.Parameter(data["0/master"].clone())
    optimizer = torch.optim.AdamW([weight], lr=0.001, foreach=False)
    optimizer.state[weight] = dict(step=torch.tensor(float(data["0/step"])),
                                   exp_avg=data["0/m"].clone(),
                                   exp_avg_sq=data["0/v"].clone())
    weight.grad = torch.full_like(weight, 0.125)
    optimizer.step()
    state = optimizer.state[weight]
    return weight.detach(), state["exp_avg"], state["exp_avg_sq"], state["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--elements", type=int, default=262144)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error("positive integers required")
    torch.set_num_threads(1)
    torch.manual_seed(17)
    refs = [OptimizerTensorRef(f"{g}/{key}", torch.rand(args.elements), False)
            for g in range(args.groups) for key in ("master", "m", "v")]
    counters = [OptimizerScalarRef(f"{g}/step", {"step": 7}, "step", False)
                for g in range(args.groups)]
    snapshot = capture_optimizer_snapshot(owner_rank=2, holder_rank=5, step=7,
                                          tensor_refs=refs, scalar_refs=counters)
    snapshot.segments = snapshot.wire_header()["segments"]
    sources = memory_replica_sources(snapshot)
    selective = zero_replica_loader(snapshot=snapshot, version=sources["0/master"].version,
                                    owner=2, holder=5, generation=0,
                                    tensor_refs=refs, scalar_refs=counters)

    def full(entries):
        values = {r.identity: torch.empty_like(r.tensor) for r in refs}
        tensors = [OptimizerTensorRef(k, v, False) for k, v in values.items()]
        scalars = [OptimizerScalarRef(r.identity, values, r.identity, False) for r in counters]
        apply_optimizer_snapshot(snapshot, tensors, scalars, restore_expert=True)
        return {k: values[k] for k in entries}

    full_bytes = sum(s["byte_count"] for s in snapshot.segments)
    reference = {r.identity: r.tensor for r in refs}
    reference.update({r.identity: r.state[r.key] for r in counters})
    expected = next_update(reference)
    for count in sorted({1, args.groups}):
        selected = {k: v for k, v in sources.items() if int(k.split("/")[0]) < count}
        plan = SimpleNamespace(state_sources=selected)
        # Give the full-copy baseline the same one-read batching advantage.
        full.batch_by_loader = True
        arms = {"full": full, "selective": selective}
        times = {name: [] for name in arms}
        for i in range(args.repeats + 1):
            for name in list(arms)[::(-1 if i % 2 else 1)]:
                resolver = StagingResolver({s.locator: arms[name] for s in selected.values()})
                start = time.perf_counter()
                with stage(resolver.resolve(plan)) as finish:
                    result = finish().by_identity
                elapsed = (time.perf_counter() - start) * 1000
                if result.keys() != selected.keys():
                    raise RuntimeError("unexpected identities")
                for key, value in result.items():
                    torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
                for value, target in zip(next_update(result), expected):
                    torch.testing.assert_close(value, target, rtol=0, atol=0)
                del result
                if i:
                    times[name].append(elapsed)
        print(json.dumps(dict(groups=args.groups, selected=count, elements=args.elements,
                              full_copy_bytes=full_bytes, selective_copy_bytes=full_bytes*count//args.groups,
                              median_ms={k: statistics.median(v) for k, v in times.items()},
                              trials_ms=times, next_adamw_update_equal=True)))


if __name__ == "__main__":
    main()
