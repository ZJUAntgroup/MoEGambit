import json
from pathlib import Path
import runpy
import pytest


@pytest.mark.parametrize("nodes", [4, 5])
def test_suite_report(tmp_path, nodes):
    report = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                                 "examples/deepspeed/p0_suite.py"))["report"]
    fault = nodes == 5
    name = "direct_1" if fault else "overlap_1"
    (tmp_path / "node0").mkdir()
    (tmp_path / "node0/config.json").write_text(json.dumps(
        dict(runs=[name], nodes=nodes, case="test")))
    state = tmp_path / name / "test/state"
    state.mkdir(parents=True)
    result = dict(rank0_window_seconds=30, rank0_final_loss=2.1, world_size=32,
                  rank0_window_start_step=0, global_step=16,
                  safe_point_to_next_step_s=5 if fault else None,
                  pipeline_parallel_size=4 if fault else 1, expert_parallel_size=8,
                  rank0_replica_stats=dict(ack_wait_seconds=1, aborted=False,
                                           pending_step=None, overlap=True))
    if fault:
        (state / "replacement.json").write_text(json.dumps(dict(
            resume_step=12, rollback_steps=0, optimizer_direct_receive_bytes=12)))
        (state / "fault_injected.json").write_text(json.dumps(dict(rank=1, step=12)))
    (state / "completed.json").write_text(json.dumps(result))
    report(tmp_path)
    assert (tmp_path / "comparison.csv").is_file()
    assert json.loads((tmp_path / "result.json").read_text())[name.split("_")[0]]["seconds"] == 30
    result["world_size"] = 64
    (state / "completed.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        report(tmp_path)
