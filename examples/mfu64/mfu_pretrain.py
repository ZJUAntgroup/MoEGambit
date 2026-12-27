"""Observe real commits/FLOPs and the existing EDP-peer simulation; no made-up timings."""
import functools
import inspect
import json
import os
from pathlib import Path
import runpy
import time
import traceback

from mfu_runtime import load_transformer_engine


def train(state, events):
    load_transformer_engine()
    from megatron.training import training as tr

    raw_flops = tr.num_floating_point_operations
    raw_log = tr.training_log
    signature = inspect.signature(raw_log)

    @functools.wraps(raw_flops)
    def flops(args, batch_size):
        value = raw_flops(args, batch_size)
        state["flops_per_step"] = value
        return value

    @functools.wraps(raw_log)
    def log(*args, **kwargs):
        result = raw_log(*args, **kwargs)
        bound = signature.bind(*args, **kwargs).arguments
        step = int(bound["iteration"])
        skipped = int(bound["skipped_iter"])
        state["last_step"] = step
        state["skipped"] += skipped
        cfg = tr.get_args()
        value = raw_flops(cfg, cfg.global_batch_size)
        state.update(flops_per_step=value, global_batch_size=cfg.global_batch_size,
                     seq_length=cfg.seq_length, expert_bias=cfg.moe_router_enable_expert_bias,
                     aux_loss_coeff=cfg.moe_aux_loss_coeff)
        if events:
            events.write(json.dumps({"step": step, "skipped": skipped,
                                     "flops": value, "monotonic": time.monotonic()}) + "\n")
        return result

    tr.num_floating_point_operations = flops
    tr.training_log = log

    if os.environ.get("MFU_ARM") == "peer":
        from moegambit.adapters.megatron.moe.recovery_controller import RecoveryController

        raw_peer = RecoveryController._execute_full_peer_recovery_path

        @functools.wraps(raw_peer)
        def peer(self, ready_record, step, decision=None):
            start = time.monotonic()
            result = raw_peer(self, ready_record, step, decision)
            state["peer_events"].append({"step": step, "seconds": time.monotonic() - start,
                                          "path": self._last_recovery_path})
            return result

        RecoveryController._execute_full_peer_recovery_path = peer

    entrypoint = Path(os.environ["CODE_DIR"]) / "Megatron-LM/pretrain_gpt.py"
    runpy.run_path(str(entrypoint), run_name="__main__")


def main():
    root = Path(os.environ["MFU_PHASE_DIR"])
    rank = int(os.environ["RANK"])
    root.mkdir(parents=True, exist_ok=True)
    state = {"rank": rank, "last_step": None, "skipped": 0,
             "peer_events": [], "flops_per_step": None}
    complete = root / f"complete.rank_{rank}.json"
    failed = root / f"FAILED.rank_{rank}.txt"
    events = (root / f"commits.rank_{rank}.jsonl").open("a", buffering=1) if rank == 0 else None
    try:
        train(state, events)
    except SystemExit as exc:
        if exc.code in (None, 0):
            complete.write_text(json.dumps(state, indent=2))
        else:
            failed.write_text(traceback.format_exc())
        raise
    except BaseException:
        failed.write_text(traceback.format_exc())
        raise
    else:
        complete.write_text(json.dumps(state, indent=2))
    finally:
        if events:
            events.close()


if __name__ == "__main__":
    from torch.distributed.elastic.multiprocessing.errors import record

    record(main)()
