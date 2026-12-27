"""Two local GPUs. Controlled failure between two NCCL generations."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import timedelta
from types import SimpleNamespace as NS

from moegambit.control.supervisor import recover_once
from moegambit.runtime.recovery_plan import RecoveryMode
from moegambit.state.catalog import StateSource, StateSourceKind
from moegambit.state.version import StateVersion

root = Path(sys.argv[1]).resolve()


def wait(path):
    end = time.monotonic()+150
    while not path.exists():
        if time.monotonic() >= end:
            raise TimeoutError(str(path))
        time.sleep(.02)


def worker(role):
    import torch
    import torch.distributed as dist
    from vmm_checkpoint.client import allocation_pool
    from vmm_checkpoint.driver import Driver
    from vmm_checkpoint.remap import request_remap

    rank = int(role != "survivor")
    torch.cuda.set_device(rank)

    def join(epoch):
        dist.init_process_group("nccl", rank=rank, world_size=2,
                                init_method=(root/epoch).as_uri(), timeout=timedelta(seconds=90))

    boundary = dict(iteration=1)
    lib = os.environ["LIBRARY"]
    if role == "replacement":
        state = request_remap(root, 0, "repair", rank=1, generation=root.name,
                              boundary=boundary, driver=Driver(lib), device=1)
        x = state["x"]
    else:
        join("first")
        x = torch.full((4096,), float(rank+1), device="cuda")
        dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.destroy_process_group()
        if rank:
            with allocation_pool(lib, 1, ttl=240) as client:
                client.bind(root, rank, 2, 0)
                saved = x.clone()
                torch.cuda.synchronize()
                client.publish(dict(rank=1, boundary=boundary, x=saved))
                os._exit(73)
        (root/"ready").touch()
        wait(root/"rebuild")
    join("second")
    dist.all_reduce(x)
    torch.testing.assert_close(x, torch.full_like(x, 6), atol=0, rtol=0)
    dist.barrier()
    dist.destroy_process_group()
    (root/role).touch()


class Site:
    def spawn(self, role):
        self.jobs[role] = subprocess.Popen([sys.executable, __file__, str(root), role])
        return self.jobs[role]

    def isolate(self, ranks):
        return ranks if self.jobs["owner"].poll() == 73 else ()

    def freeze_survivors(self, ranks):
        wait(root/"ready")
        return self.jobs["survivor"].poll() is None

    def healthy_devices(self):
        return [1]  # Controlled process loss only.

    def keeper_ranks(self):
        from vmm_checkpoint.control import socket_prefix
        prefix = Path(socket_prefix(root, 0))
        return [1] if list(prefix.parent.glob(prefix.name+"1-vmm-*.sock")) else []

    def prepare(self, failed, local):
        if local != (1,):
            raise RuntimeError("missing Keeper")
        source = StateSource(StateSourceKind.LOCAL, StateVersion(1), "keeper",
                             dict(rank=1, generation=root.name))
        return NS(plan=NS(failed_ranks=failed, resume_step=1, mode=RecoveryMode.PEER,
                          state_sources={"x": source}))

    def launch_replacements(self, assignment):
        return self.spawn("replacement").wait(timeout=210) == 0

    def rebuild_survivors(self, assignment):
        (root/"rebuild").touch()

    def await_commit(self, assignment, step):
        return (step == 2 and self.jobs["survivor"].wait(timeout=180) == 0
                and all((root/r).exists() for r in ("survivor", "replacement")))

    def restart(self, reason):
        raise RuntimeError(f"restart required: {reason}")

    def abort(self):
        raise RuntimeError("isolation failed")


if len(sys.argv) > 2:
    worker(sys.argv[2])
else:
    root.mkdir(parents=True)
    os.environ.update(MEGATRON_VMM_REMAP="1", MEGATRON_VMM_GENERATION=root.name,
                      MEGATRON_VMM_KEEPER_LOG_DIR=str(root))
    site = Site()
    site.jobs = {}
    try:
        site.spawn("survivor")
        if site.spawn("owner").wait(timeout=210) != 73:
            raise RuntimeError("failure injection missed")
        start = time.monotonic()
        samples = [dict(rank=i, alert=p.poll() is not None,
                        status="process_exited" if p.poll() is not None else "ok")
                   for i,p in enumerate(site.jobs.values())]
        result = recover_once(samples, 2, site)
        if result != "committed":
            raise RuntimeError(result)
        (root/"result.json").write_text(json.dumps(dict(result=result, seconds=time.monotonic()-start)))
    finally:
        for job in site.jobs.values():
            if job.poll() is None:
                job.kill()
            job.wait()
