"""Linux single-GPU remap smoke test. Only the dedicated child exits abruptly."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import uuid

import torch
from vmm_checkpoint.client import allocation_pool
from vmm_checkpoint.driver import Driver
from vmm_checkpoint.remap import request_remap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", default="build/vmm_checkpoint.so")
    parser.add_argument("--root", default="/personal/111result/vmm_remap")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    boundary = dict(iteration=12)
    if args.child:
        with allocation_pool(args.library, 0, ttl=120) as client:
            client.bind(args.root, 0, 1, 0)
            master = torch.arange(4096, device="cuda", dtype=torch.float32)
            payload = dict(rank=0, boundary=boundary, master=master,
                           weight=master.bfloat16(), view=master[3::4])
            torch.cuda.synchronize()
            client.publish(payload)
            os._exit(73)
    generation = uuid.uuid4().hex
    root = Path(args.root) / generation
    root.mkdir(parents=True)
    env = dict(os.environ, MEGATRON_VMM_GENERATION=generation, MEGATRON_VMM_REMAP="1")
    result = subprocess.run([sys.executable, __file__, "--library", args.library,
                             "--root", str(root), "--child"], env=env, timeout=180)
    if result.returncode != 73:
        raise RuntimeError(f"owner failed before publication {result.returncode}")
    torch.cuda.set_device(0)
    expected = torch.arange(4096, device="cuda", dtype=torch.float32)
    payload = request_remap(root, 0, "test", rank=0, generation=generation,
                            boundary=boundary, driver=Driver(args.library), device=0)
    for key, target in dict(master=expected, weight=expected.bfloat16(), view=expected[3::4]).items():
        torch.testing.assert_close(payload[key], target, atol=0, rtol=0)
    (root / "passed.txt").write_text("FP32 BF16 strided view passed\n")
    print(root)


if __name__ == "__main__":
    main()
