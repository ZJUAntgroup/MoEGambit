"""Prevent replay FLOPs or incomplete runs from satisfying the MFU target."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "examples/mfu64/mfu64.py"
spec = importlib.util.spec_from_file_location("mfu64", SOURCE)
mfu64 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mfu64)


def make_run(root):
    mfu64.atomic(root/"manifest.json", {"scope":"synthetic test fixture, not benchmark data",
        "start":200,"end":800,"batch":64,"seq":4096,"peak":None,"faults":[390,590,790]})
    for arm, duration in (("restart",1200),("peer",1000)):
        phase=root/arm/"gen_0"; phase.mkdir(parents=True)
        mfu64.atomic(root/arm/"timing.json", {"wall_seconds":duration})
        records=[{"step":i,"skipped":0,"flops":1e12} for i in range(201,801)]
        # Simulated duplicated log records represent replay, not extra useful work.
        if arm=="restart": records=records[:190]+records[:190]+records[190:]
        (phase/"commits.rank_0.jsonl").write_text("\n".join(json.dumps(r) for r in records))
        for rank in range(64):
            mfu64.atomic(phase/f"complete.rank_{rank}.json", {"last_step":800,"expert_bias":True,
                "aux_loss_coeff":0, "skipped":0,
                "peer_events":[{"path":"FULL_PEER_RECOVERY", "step":step}
                               for step in (391,591,791)] if arm=="peer" else []})


def test_replay_is_not_credited_as_extra_flops_and_relative_gain_needs_no_peak(tmp_path):
    make_run(tmp_path)
    result=mfu64.summarize(tmp_path)
    assert result["arms"]["restart"]["unique_flops"]==600e12
    assert result["arms"]["peer"]["unique_flops"]==600e12
    assert result["relative_effective_mfu_gain"]==pytest.approx(.2)
    assert result["target_met"] is True
    assert result["arms"]["peer"]["effective_mfu"] is None


def test_missing_rank_completion_never_reports_success(tmp_path):
    make_run(tmp_path)
    (tmp_path/"peer/gen_0/complete.rank_63.json").unlink()
    with pytest.raises(ValueError,match="64 final-rank"):
        mfu64.summarize(tmp_path)


def test_skipped_update_is_not_successful_useful_work(tmp_path):
    make_run(tmp_path)
    path=tmp_path/"peer/gen_0/commits.rank_0.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rows[100]["skipped"]=1
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError,match="missing successful unique commits"):
        mfu64.summarize(tmp_path)


def test_different_useful_flop_counts_are_rejected(tmp_path):
    make_run(tmp_path)
    path=tmp_path/"peer/gen_0/commits.rank_0.jsonl"
    path.write_text(path.read_text().replace('1000000000000.0','2000000000000.0'))
    with pytest.raises(ValueError,match="different useful model FLOPs"):
        mfu64.summarize(tmp_path)


def record_fault_skips(root, skips, *, log_skip_rows=True):
    phase = root / "peer" / "gen_0"
    log = phase / "commits.rank_0.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    for row in rows:
        if row["step"] in skips:
            row["skipped"] = 1
    if not log_skip_rows:
        rows = [row for row in rows if row["step"] not in skips]
    log.write_text("\n".join(json.dumps(row) for row in rows))
    for path in phase.glob("complete.rank_*.json"):
        record = json.loads(path.read_text())
        mfu64.atomic(path, {**record, "skipped": len(skips)})


def test_realized_report_charges_fault_skips_and_does_not_mark_suite_complete(tmp_path):
    make_run(tmp_path)
    record_fault_skips(tmp_path, {391, 591, 791})
    with pytest.raises(ValueError, match="missing successful unique commits"):
        mfu64.summarize(tmp_path)

    result = mfu64.summarize(tmp_path, realized_work=True)
    assert result["arms"]["peer"]["unapplied_logical_steps"] == [391, 591, 791]
    assert result["arms"]["peer"]["unique_steps"] == 597
    assert result["relative_realized_work_mfu_gain"] == pytest.approx(597 / 600 * 1.2 - 1)
    assert result["equal_useful_work"] is False
    assert (tmp_path / "realized_work_result.json").exists()
    assert not (tmp_path / "result.json").exists()
    assert not (tmp_path / "COMPLETE.json").exists()


@pytest.mark.parametrize("step,log_skip_rows", [(301, True), (391, False)])
def test_realized_report_rejects_unplanned_skip_or_missing_log(tmp_path, step, log_skip_rows):
    make_run(tmp_path)
    record_fault_skips(tmp_path, {step}, log_skip_rows=log_skip_rows)
    with pytest.raises(ValueError, match="missing successful unique commits"):
        mfu64.summarize(tmp_path, realized_work=True)


@pytest.mark.parametrize("key,value", [("DATA_PATH", "/mnt/retired/train"),
                                      ("CKPT_ROOT", "/personal/checkpoints")])
def test_unsafe_storage_paths_are_rejected_before_distributed_start(key, value):
    repo = SOURCE.parents[2]
    env = dict(os.environ, EP_MASTER_ADDR="192.0.2.1", NODE_RANK="0", DRY_RUN="1")
    for name in ("DATA_PATH", "CKPT_ROOT", "STORAGE_ROOT", "DATA_CACHE_ROOT", "LOG_DIR"):
        env.pop(name, None)
    env[key] = value
    result = subprocess.run(["bash", str(repo / "run_mfu64_2h.sh")], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert key in result.stderr
    assert "torch.distributed.run" not in result.stdout


def test_failure_reports_keep_the_failing_node_log_and_link_cascade(tmp_path):
    log = tmp_path / "seed" / "node_4.log"
    log.parent.mkdir()
    log.write_text("worker output\nRuntimeError: seed worker failed to initialize\n")
    try:
        raise mfu64.PhaseFailed("seed", 1, log)
    except mfu64.PhaseFailed as failure:
        mfu64.write_node_failure(tmp_path, 4, failure)

    with pytest.raises(mfu64.PeerNodeFailed, match="seed worker failed to initialize") as caught:
        mfu64.check_node_failures(tmp_path)
    mfu64.write_node_failure(tmp_path, 0, caught.value)
    original = tmp_path / "FAILED.node_4.json"
    cascade = json.loads((tmp_path / "FAILED.node_0.json").read_text())
    assert cascade["caused_by"] == str(original)
    with pytest.raises(mfu64.PeerNodeFailed) as caught_again:
        mfu64.check_node_failures(tmp_path)
    assert caught_again.value.report == original


def test_runtime_check_imports_te_backend_before_megatron(tmp_path):
    runtime = SOURCE.with_name("mfu_runtime.py")
    (tmp_path / "torch.py").write_text("__version__ = 'fake'\nversion = type('V', (), {'cuda': None})\n")
    te = tmp_path / "transformer_engine"
    te.mkdir()
    (te / "__init__.py").touch()
    (te / "pytorch.py").write_text("class Linear: pass\n")
    training = tmp_path / "megatron" / "training"
    training.mkdir(parents=True)
    (training / "training.py").write_text("import transformer_engine as te\nassert te.pytorch.Linear\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = subprocess.run([sys.executable, str(runtime)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Megatron training import OK" in result.stdout

    (te / "pytorch.py").write_text("raise ImportError('libtransformer_engine.so: undefined symbol')\n")
    result = subprocess.run([sys.executable, str(runtime)], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "libtransformer_engine.so: undefined symbol" in result.stderr


def test_local_compile_cache_retry_preserves_shared_data_and_checkpoints():
    repo = SOURCE.parents[2]
    env = dict(os.environ, PYTHON=sys.executable, EP_MASTER_ADDR="192.0.2.1",
               NODE_RANK="6", DRY_RUN="1", MFU64_LOCAL_COMPILER_CACHE="1",
               DATA_PATH="/zds/datasets/train", CKPT_ROOT="/zds/checkpoints/mfu64",
               DATA_CACHE_ROOT="/zds/data-cache/mfu64", LOG_DIR="/personal/mfu64",
               TRITON_CACHE_DIR="/zds/previous-cache/triton")
    result = subprocess.run(["bash", str(repo / "run_mfu64_2h.sh")], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert "inductor=/tmp/moegambit-mfu64-preview/torchinductor" in result.stdout
    assert "triton=/tmp/moegambit-mfu64-preview/triton" in result.stdout
    assert '"data": "/zds/datasets/train"' in result.stdout
    assert '"ckpt": "/zds/checkpoints/mfu64"' in result.stdout
    assert '"local_compiler_cache": true' in result.stdout


def test_original_qwen_layout_and_two_fault_budget(monkeypatch, tmp_path):
    for name in ("MFU64_MODEL_PROFILE", "NUM_LAYERS", "HIDDEN_SIZE", "NUM_EXPERTS", "WALL_BUDGET_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MFU64_FAULT_COUNT", "2")
    for key, value in {"CODE_DIR": str(SOURCE.parents[2]), "MASTER_ADDR": "192.0.2.1",
                       "DATA_PATH": "/zds/dataset/train", "TOKENIZER_DIR": "/zds/tokenizer"}.items():
        monkeypatch.setenv(key, value)
    config = mfu64.config()
    assert config["budget_s"] == 0
    assert config["faults"] == [390, 590]
    assert mfu64.peer_fault_env(config)["MOEGAMBIT_FAULT_INJECT_PLAN"] == "391:1;591:1"
    assert config["start"] == 200 and config["end"] == 600
    command = mfu64.training_command(config, tmp_path, 0, None, tmp_path, 200, "seed")
    for flag, expected in {"--num-layers": "48", "--hidden-size": "2048", "--num-experts": "128",
                           "--moe-ffn-hidden-size": "768", "--num-attention-heads": "32",
                           "--num-query-groups": "4", "--train-iters": "600",
                           "--save-interval": "200", "--exit-interval": "200"}.items():
        assert command[command.index(flag) + 1] == expected
    assert "--qk-layernorm" in command


def test_retry_uses_original_restart_time_and_ignores_incomplete_old_peer(tmp_path):
    original = tmp_path / "original"
    retry = tmp_path / "retry"
    make_run(original)
    retry.mkdir()
    (original / "peer").rename(retry / "peer")
    mfu64.atomic(original / "peer" / "timing.json", {"wall_seconds": 10})
    frozen_manifest = json.loads((original / "manifest.json").read_text())
    mfu64.atomic(retry / "manifest.json", {**frozen_manifest, "restart_source": str(original)})
    result = mfu64.summarize(retry)
    assert result["status"] == "complete"
    assert result["restart_source"] == str(original)
    assert result["arms"]["restart"]["wall_seconds"] == 1200
    assert result["arms"]["peer"]["wall_seconds"] == 1000
    assert result["relative_effective_mfu_gain"] == pytest.approx(.2)
    assert not (original / "result.json").exists()


def test_retry_refuses_a_missing_original_seed_shard(monkeypatch, tmp_path):
    original = tmp_path / "original"
    make_run(original)
    for key, value in {"CODE_DIR": str(SOURCE.parents[2]), "MASTER_ADDR": "192.0.2.1",
                       "DATA_PATH": "/zds/dataset/train", "TOKENIZER_DIR": "/zds/tokenizer",
                       "MFU64_FAULT_COUNT": "3"}.items():
        monkeypatch.setenv(key, value)
    config = mfu64.config()
    config.update(ckpt=str(tmp_path / "ckpt"), commit="original",
                  source_sha256={}, experiment_sha256={"mfu_pretrain.py": "same", "mfu_runtime.py": "same"})
    mfu64.atomic(original / "manifest.json", config)
    monkeypatch.setattr(mfu64.subprocess, "check_output", lambda *a, **kw: "")
    seed = Path(config["ckpt"]) / "seed"
    seed.mkdir(parents=True)
    (seed / "latest_checkpointed_iteration.txt").write_text("200\n")
    for tp in range(2):
        for pp in range(4):
            for ep in range(4):
                shard = seed / "iter_0000200" / f"mp_rank_{tp:02d}_{pp:03d}_{ep:03d}" / "model_optim_rng.pt"
                shard.parent.mkdir(parents=True)
                shard.write_bytes(b"fixture")
    assert mfu64.validate_restart_source(original, config, tmp_path)[0] == seed.resolve()
    shard.unlink()
    with pytest.raises(ValueError, match="Missing or empty seed checkpoint shard"):
        mfu64.validate_restart_source(original, config, tmp_path)


def test_peer_retry_can_join_rendezvous_without_standalone_import(monkeypatch, tmp_path):
    source = tmp_path / "original"
    repo = SOURCE.parents[2]
    monkeypatch.setattr(sys, "argv", [str(SOURCE), "--peer-from", str(source), "--skip-runtime-preflight"])
    monkeypatch.setattr(mfu64, "config", lambda: {
        "node": 0, "root": str(tmp_path / "retry"), "ckpt": str(tmp_path / "retry_ckpt"),
        "code": str(repo), "layers": 48, "experts": 128, "port": 26970, "budget_s": 0,
    })
    monkeypatch.setattr(mfu64.subprocess, "check_output", lambda *_, **__: "revision\n")
    monkeypatch.setattr(mfu64, "validate_restart_source", lambda *_, **__:
                        (tmp_path / "original_ckpt" / "seed", {"wall_seconds": 5455.5}))
    monkeypatch.setattr(mfu64.subprocess, "run", lambda *_, **__:
                        pytest.fail("a standalone import blocked rendezvous"))

    class ReachedRendezvous(Exception):
        pass

    def record_start(path, data):
        assert path.name == "started.node_0.json"
        assert data["skip_runtime_preflight"] is True
        assert data["restart_source"] == str(source)
        raise ReachedRendezvous

    monkeypatch.setattr(mfu64, "atomic", record_start)
    with pytest.raises(ReachedRendezvous):
        mfu64.main()
