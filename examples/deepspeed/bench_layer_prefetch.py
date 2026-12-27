"""Measure standby cache fill using packed BF16 files and check every output."""
import argparse
import contextlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

import torch

from moegambit.adapters.deepspeed import packed_moe as packed


def cpu_copy(state):
    # Use ordinary host memory on CPU machines. No simulated I/O delays.
    tensors = state[packed.PACKED_EXPERT_TENSORS_KEY]
    for name, tensor in tensors.items():
        tensors[name] = tensor.clone()
    return 0, None


def trial(root, paths, pipeline, stage):
    worker = packed.PackedExpertPrefetcher(
        root, mp_rank=0, ep_rank=0, expected_layers=len(paths),
        max_bytes=sum(p.stat().st_size for p in paths),
        pin_memory=stage != "none", pipeline=pipeline,
    )
    with contextlib.redirect_stdout(sys.stderr):
        start = time.perf_counter()
        worker._prefetch_tag("step1")
        ms = (time.perf_counter() - start) * 1000
    status = worker.stop()
    if not status["completed"] or status["error"]:
        raise RuntimeError(status)
    for layer, path in enumerate(paths):
        cached = packed.take_cached_packed_expert(path)
        if cached is None:
            raise RuntimeError(f"unexpected cache miss on layer {layer}")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if cached["layer_id"] != layer:
            raise RuntimeError("layer order mismatch")
        for name, expected in saved[packed.PACKED_EXPERT_TENSORS_KEY].items():
            actual = cached[packed.PACKED_EXPERT_TENSORS_KEY][name]
            if not torch.equal(actual, expected) or actual.dtype != expected.dtype:
                raise RuntimeError(f"layer {layer} tensor {name} mismatch")
            if stage == "pin" and not actual.is_pinned():
                raise RuntimeError("pageable memory in pin benchmark")
    return ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--stage", choices=["cpu-copy", "pin", "none"], default="cpu-copy")
    parser.add_argument("--directory", type=Path, help="temporary checkpoint parent")
    args = parser.parse_args()
    if min(args.width, args.repeats) < 1 or args.layers < 2:
        parser.error("supply positive sizes and at least two layers")
    if args.stage == "pin" and not torch.cuda.is_available():
        parser.error("pin requires CUDA")
    torch.set_num_threads(1)
    torch.manual_seed(17)
    samples = {"serial": [], "pipeline": []}
    with tempfile.TemporaryDirectory(dir=args.directory) as directory:
        root = Path(directory)
        (root / "step1").mkdir()
        paths = []
        for layer in range(args.layers):
            path = Path(packed.packed_expert_checkpoint_name(
                root, layer_id=layer, ep_rank=0, mp_rank=0, tag="step1"))
            state = packed.build_packed_expert_state(
                layer_id=layer, ep_rank=0, mp_rank=0, module_path=f"layers.{layer}",
                global_expert_start=0, num_local_experts=1,
                tensors={f"w{i}": torch.rand(1, args.width, args.width, dtype=torch.bfloat16)
                         for i in (1, 2, 3)})
            torch.save(state, path)
            paths.append(path)
        (root / "latest").write_text("step1")
        context = (patch.object(packed, "_pin_packed_tensors", cpu_copy)
                   if args.stage == "cpu-copy" else contextlib.nullcontext())
        with context:
            for rep in range(args.repeats + 1):
                for arm in (list(samples) if rep % 2 == 0 else reversed(samples)):
                    ms = trial(root, paths, arm == "pipeline", args.stage)
                    if rep:
                        samples[arm].append(ms)
    medians = {arm: statistics.median(values) for arm, values in samples.items()}
    print(json.dumps(dict(stage=args.stage, layers=args.layers, width=args.width,
                          tensor_bytes=6 * args.layers * args.width**2,
                          samples_ms=samples, median_ms=medians,
                          ratio=medians["serial"] / medians["pipeline"])))


if __name__ == "__main__":
    main()
