"""The experiment pipeline: batching, seeding, shifted instances, resuming, report, figures, CLI."""
import json

import numpy as np
import pytest

from voa.analysis import a12, holm, load_all, write_report
from voa.cli import main
from voa.experiments import (GPU_NAME, VOA_NAME, VoaTask, build_batches, execute_batch, execute_voa,
                             load_runs, run_gpu, run_scaling, run_voa, shift_vector)

SMALL = dict(functions=["sphere", "rastrigin"], dims=[5], runs=4, max_fes=3_000, base_seed=7)


def test_batches_cover_every_run_once():
    batches = build_batches("L", ["sphere", "ackley"], [5, 10], runs=30, batch_runs=7, max_fes=None,
                            shifted=False, base_seed=1)
    for f in ("sphere", "ackley"):
        for d in (5, 10):
            runs = sorted(r for b in batches if (b.function, b.dim) == (f, d) for r in b.runs)
            assert runs == list(range(30))
    assert len({b.seed() for b in batches}) == len(batches)


def test_shifted_protocol_skips_schwefel_2_26():
    batches = build_batches("L", ["sphere", "schwefel_2_26"], [5], 2, 2, 100, shifted=True, base_seed=1)
    assert {b.function for b in batches} == {"sphere"}


def test_both_algorithms_see_the_same_shifted_instance():
    o = shift_vector("sphere", 5, 3, 7)
    np.testing.assert_array_equal(o, shift_vector("sphere", 5, 3, 7))
    assert not np.array_equal(o, shift_vector("sphere", 5, 4, 7))
    voa = execute_voa(VoaTask("sphere", 5, 3, 2_000, True, 7))
    (gpu,) = [r for r in execute_batch(build_batches("G", ["sphere"], [5], 4, 4, 2_000, True, 7)[0],
                                       __import__("torch").device("cpu"), __import__("torch").float64)
              if r["run"] == 3]
    assert voa["f_opt"] == gpu["f_opt"] and voa["shifted"] and gpu["shifted"]


def test_record_fields():
    rec = execute_voa(VoaTask("sphere", 5, 0, 2_000, False, 7))
    assert rec["algorithm"] == VOA_NAME and rec["fes"] == 2_000 and rec["key"].startswith("VOA|sphere|5|0|")
    assert set(rec["diagnostics"]) == {"config", "final_population", "history(fes,pop,intensity)"}


def test_runs_resume_and_parallel_workers_match_one_process(tmp_path):
    a = run_gpu(tmp_path / "a", shifted=False, device="cpu", dtype="float64", batch_runs=2, **SMALL)
    first = load_runs(a)
    assert len(first) == 8 and all(r["algorithm"] == f"{GPU_NAME}-cpu-float64" for r in first)
    run_gpu(tmp_path / "a", shifted=False, device="cpu", dtype="float64", batch_runs=2, **SMALL)
    assert len(load_runs(a)) == 8  # nothing re-run
    b = run_gpu(tmp_path / "b", shifted=False, device="cpu", dtype="float64", batch_runs=2, workers=2, **SMALL)
    key = lambda r: r["key"]
    assert [r["best_error"] for r in sorted(first, key=key)] == [r["best_error"] for r in sorted(load_runs(b), key=key)]

    v = run_voa(tmp_path / "a", shifted=False, workers=2, **SMALL)
    assert len(load_runs(v)) == 8
    run_voa(tmp_path / "a", shifted=False, workers=2, **SMALL)
    assert len(load_runs(v)) == 8


def test_report_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    run_voa(tmp_path, shifted=False, workers=1, **SMALL)
    run_gpu(tmp_path, shifted=False, device="cpu", dtype="float64", batch_runs=4, **SMALL)
    assert {r["algorithm"] for r in load_all(tmp_path)} == {VOA_NAME, f"{GPU_NAME}-cpu-float64"}
    text = write_report(tmp_path).read_text()
    assert "VOA-GPU" in text and "VOA mean" in text and "savoa" not in text.lower()
    assert (tmp_path / "summary.csv").exists()
    assert main(["figures", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "figures" / "convergence_5D.pdf").exists()
    assert (tmp_path / "figures" / "errors_5D.png").exists()


def test_scaling_records_speedup(tmp_path):
    path = run_scaling(tmp_path, ["sphere"], [5], [1, 2], 2_000, ["cpu"], ["float64"], voa_runs=1, base_seed=1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2 and all(r["speedup"] > 0 and r["voa_seconds_per_run"] > 0 for r in rows)


def test_statistics():
    x, y = np.arange(10.0), np.arange(10.0) + 100
    assert a12(x, y) == 0 and a12(y, x) == 1 and a12(x, x) == 0.5
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_cli_end_to_end(tmp_path, capsys):
    common = ["--out", str(tmp_path), "--dims", "5", "--functions", "sphere", "--runs", "2", "--max-fes", "2000"]
    assert main(["voa", *common, "--workers", "1"]) == 0
    assert main(["gpu", *common, "--device", "cpu", "--dtypes", "float64,float32"]) == 0
    assert main(["report", "--out", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir() if (p / "runs.jsonl").exists()) == [
        "VOA", "VOA-GPU-cpu-float32", "VOA-GPU-cpu-float64"]
    assert main(["doctor", "--device", "cpu"]) == 0


def _oom_above(limit, original):
    """A VOAGPU.run that raises CUDA's out-of-memory error for batches larger than ``limit``."""
    import torch

    def run(self, problem, seed):
        if problem.n_runs > limit:
            raise torch.cuda.OutOfMemoryError("simulated")
        return original(self, problem, seed)
    return run


def test_a_batch_that_runs_out_of_memory_is_split_and_completed(tmp_path, monkeypatch):
    from voa.gpu import VOAGPU

    monkeypatch.setattr(VOAGPU, "run", _oom_above(2, VOAGPU.run))
    path = run_gpu(tmp_path, ["sphere"], [5], runs=5, max_fes=2_000, shifted=False, base_seed=3,
                   device="cpu", dtype="float64", batch_runs=5)
    recs = load_runs(path)
    assert sorted(r["run"] for r in recs) == [0, 1, 2, 3, 4]
    assert max(r["batch_size"] for r in recs) <= 2
    assert not (path.parent / "failures.jsonl").exists()


def test_scaling_stops_a_series_at_the_first_out_of_memory(tmp_path, monkeypatch):
    from voa.gpu import VOAGPU

    monkeypatch.setattr(VOAGPU, "run", _oom_above(2, VOAGPU.run))
    path = run_scaling(tmp_path, ["sphere"], [5], [1, 2, 4, 8], 2_000, ["cpu"], ["float64"], voa_runs=0, base_seed=1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["concurrent_runs"] for r in rows if not r.get("out_of_memory")] == [1, 2]
    assert [r["concurrent_runs"] for r in rows if r.get("out_of_memory")] == [4]
