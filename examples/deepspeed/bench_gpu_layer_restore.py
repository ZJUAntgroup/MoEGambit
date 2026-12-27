"""Single-GPU BF16 recovery from pinned memory through the first backward."""
import argparse
import contextlib
import json
import statistics
import sys
import time

import torch

from moegambit.adapters.deepspeed.layer_restore import ExpertLayerRestore


class IndependentMasters:
    """The benchmark isolates expert H2D copies from the ZeRO optimizer."""

    def _restore_from_bit16_weights(self):
        raise AssertionError("unexpected master refresh")


def run(model, state, x, counts, arm):
    device = x.device
    # Poison all destinations to catch stale reads even on subsequent runs.
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(float("nan"))
    model.zero_grad(set_to_none=True)
    first = torch.cuda.Event(enable_timing=True)
    start = torch.cuda.Event(enable_timing=True)
    forward = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    start.record()
    plan = None
    if arm == "eager":
        model.load_state_dict(state)
    elif arm == "bulk":
        # A stronger control: queue every H2D copy on the compute stream.
        with torch.no_grad():
            for key, dst in model.named_parameters():
                dst.copy_(state[key], non_blocking=True)
    else:
        plan = ExpertLayerRestore(model, device)
        with plan.capture(IndependentMasters(), type(model[0])):
            model.load_state_dict(state)
        if plan.count != len(model):
            raise RuntimeError("benchmark unexpectedly fell back to eager load")
        plan.arm()
    y = x
    for index, layer in enumerate(model):
        y = y + layer(y, counts)
        if index == 0:
            first.record()
    forward.record()
    y.float().square().mean().backward()
    if plan:
        plan.complete()
    torch.cuda.synchronize(device)
    elapsed = 1000 * (time.perf_counter() - t0)
    metrics = {"first_layer_ms": start.elapsed_time(first),
               "forward_ms": start.elapsed_time(forward), "through_backward_ms": elapsed}
    if not torch.isfinite(y).all():
        raise RuntimeError(f"non-finite output for {arm}")
    for name, param in model.named_parameters():
        if not torch.equal(param.cpu(), state[name]):
            raise RuntimeError(f"wrong weight for {arm}: {name}")
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"non-finite gradient for {arm}: {name}")
    return metrics, y.detach().clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=2)
    parser.add_argument("--tokens-per-expert", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if min(vars(args).values()) <= 0 or args.layers < 2:
        parser.error("use at least two layers and positive sizes")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("a BF16-capable CUDA device is required")
    with contextlib.redirect_stdout(sys.stderr):
        from deepspeed.moe.ep_experts import GroupedExperts

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1234)
    model = torch.nn.ModuleList(
        GroupedExperts(args.width, 2 * args.width, args.experts, use_grouped_mm=False)
        for _ in range(args.layers)
    ).to(device=device, dtype=torch.bfloat16)
    state = {}
    for name, param in model.named_parameters():
        param.ds_zero_placement_family = "autoep_expert"
        state[name] = torch.empty_like(param, device="cpu", pin_memory=True)
        state[name].normal_(std=0.25 / args.width**0.5)
    x = torch.randn(args.experts * args.tokens_per_expert, args.width,
                    dtype=torch.bfloat16, device=device)
    # The reference expert loop uses host counts. Avoid a per-layer D2H sync.
    counts = torch.full((args.experts,), args.tokens_per_expert, dtype=torch.long)
    arms = ["eager", "bulk", "layer"]
    samples = {name: [] for name in arms}
    expected = grads = None
    for i in range(args.repeats + 1):
        pivot = i % len(arms)
        for arm in arms[pivot:] + arms[:pivot]:
            metrics, output = run(model, state, x, counts, arm)
            if expected is None:
                expected = output
                grads = [p.grad.cpu() for p in model.parameters()]
            if not torch.equal(output, expected):
                raise RuntimeError(f"output mismatch for {arm}")
            if any(not torch.equal(p.grad.cpu(), ref) for p, ref in zip(model.parameters(), grads)):
                raise RuntimeError(f"gradient mismatch for {arm}")
            if i:
                samples[arm].append(metrics)
    medians = {
        arm: {key: statistics.median(row[key] for row in rows) for key in rows[0]}
        for arm, rows in samples.items()
    }
    print(json.dumps(dict(device=torch.cuda.get_device_name(device), torch_version=torch.__version__,
                          config=vars(args), dtype="bf16", weights_bytes=sum(
                              p.numel() * p.element_size() for p in model.parameters()),
                          samples=samples, medians=medians, exact_match=True)))


if __name__ == "__main__":
    main()
