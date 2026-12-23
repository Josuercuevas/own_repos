import json

import pytest

from voa_gpu.cli import main
from voa_gpu.experiments import build_batches, load_runs, shift_vector


def test_batches_cover_every_run_once_and_skip_unshiftable_functions():
    bs = build_batches("x", ["sphere", "schwefel_2_26"], [30, 100], 30, 8, None, True, 1)
    assert {b.function for b in bs} == {"sphere"}
    runs = [r for b in bs if b.dim == 30 for r in b.runs]
    assert runs == list(range(30)) and bs[0].max_fes == 1_000_000
    assert len({b.seed() for b in bs}) == len(bs)


def test_shift_is_the_same_instance_as_the_reference_harness():
    import savoa.experiments as sx
    import numpy as np
    want = sx.Task("savoa", "rastrigin", 30, 4, 1000, True, 7).shift_vector()
    np.testing.assert_array_equal(shift_vector("rastrigin", 30, 4, 7), want)


def test_end_to_end_run_reference_report_and_resume(tmp_path, capsys):
    common = ["--out", str(tmp_path), "--dims", "5", "--functions", "sphere,rastrigin", "--runs", "4",
              "--max-fes", "3000"]
    assert main(["run", *common, "--device", "cpu", "--batch-runs", "3", "--dtypes", "float64,float32"]) == 0
    assert main(["reference", *common, "--workers", "1"]) == 0
    gpu = load_runs(tmp_path / "voa-cpu-float64" / "runs.jsonl")
    assert len(gpu) == 8 and {r["batch_size"] for r in gpu} == {3, 1}
    assert len(load_runs(tmp_path / "voa-cpu-float32" / "runs.jsonl")) == 8
    assert len(load_runs(tmp_path / "reference" / "runs.jsonl")) == 8
    assert set(gpu[0]) >= set(load_runs(tmp_path / "reference" / "runs.jsonl")[0])  # superset of savoa's record
    # resumable: nothing left to do
    capsys.readouterr()
    main(["run", *common, "--device", "cpu", "--batch-runs", "3"])
    assert "0 batches" in capsys.readouterr().out
    assert len(load_runs(tmp_path / "voa-cpu-float64" / "runs.jsonl")) == 8
    assert main(["report", "--out", str(tmp_path)]) == 0
    text = (tmp_path / "REPORT.md").read_text()
    assert "voa-cpu-float64" in text and "rastrigin" in text and "Totals" in text
    assert (tmp_path / "summary.csv").read_text().count("\n") == 1 + 4


def test_scaling(tmp_path):
    assert main(["scaling", "--out", str(tmp_path), "--functions", "sphere", "--dims", "5",
                 "--batch-sizes", "1,3", "--max-fes", "2000", "--devices", "cpu", "--dtypes", "float64",
                 "--reference-runs", "1"]) == 0
    rows = load_runs(tmp_path / "scaling" / "scaling.jsonl")
    assert [r["concurrent_runs"] for r in rows] == [1, 3]
    assert all(r["speedup"] > 0 for r in rows)
    assert (tmp_path / "scaling" / "scaling.csv").exists()


def test_doctor_on_cpu(capsys):
    assert main(["doctor", "--device", "cpu"]) == 0
    assert "RESULT: OK" in capsys.readouterr().out


def test_overflowing_function_is_recorded_and_skipped(tmp_path):
    # prod |x_i| of Schwefel 2.22 overflows float32 at 100D: the batch fails, the study goes on
    assert main(["run", "--out", str(tmp_path), "--dims", "100", "--functions", "schwefel_2_22,sphere",
                 "--runs", "2", "--max-fes", "500", "--device", "cpu", "--dtypes", "float32"]) == 0
    fails = load_runs(tmp_path / "voa-cpu-float32" / "failures.jsonl")
    assert [f["function"] for f in fails] == ["schwefel_2_22"]
    assert {r["function"] for r in load_runs(tmp_path / "voa-cpu-float32" / "runs.jsonl")} == {"sphere"}
