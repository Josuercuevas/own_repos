import json

import numpy as np
import pytest

from savoa.experiments import Task, build_tasks, execute, main, make_algorithm
from savoa.reference import FUNCTION_ORDER, MAX_FES, REPORTED, VOA_SETTINGS
from savoa.report import audit_reported_tests, welch_from_stats


def test_reference_tables_are_complete():
    for dim in (30, 100, 1000):
        assert set(REPORTED[dim]) == set(FUNCTION_ORDER)
        assert set(VOA_SETTINGS[dim]) == set(FUNCTION_ORDER)
    assert MAX_FES == {30: 1_000_000, 100: 2_000_000, 1000: 5_000_000}


def test_voa_uses_the_doe_setting_of_each_function():
    algo = make_algorithm("voa", "rastrigin", 30)
    assert (algo.config.n_strong, algo.config.growth_rate_strong, algo.config.growth_rate_common) == (5, 2, 8)


def test_seeds_are_stable_and_distinct():
    tasks = build_tasks(["savoa", "voa"], ["sphere", "ackley"], [30], 3, 1000, False, 7)
    states = [tuple(t.seed_sequence().generate_state(4)) for t in tasks]
    assert len(set(states)) == len(states)
    again = build_tasks(["savoa", "voa"], ["sphere", "ackley"], [30], 3, 1000, False, 7)
    assert states == [tuple(t.seed_sequence().generate_state(4)) for t in again]


def test_shift_is_shared_by_algorithms_in_the_same_run():
    a = Task("savoa", "sphere", 10, 4, 100, True, 1).shift_vector()
    b = Task("voa", "sphere", 10, 4, 100, True, 1).shift_vector()
    c = Task("voa", "sphere", 10, 5, 100, True, 1).shift_vector()
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_single_run_is_reproducible():
    t = Task("savoa", "rastrigin", 10, 0, 3_000, False, 11)
    assert execute(t)["best_error"] == execute(t)["best_error"]


def test_cli_run_is_resumable_and_report_is_written(tmp_path, capsys):
    args = ["run", "--out", str(tmp_path), "--dims", "5", "--runs", "2", "--max-fes", "500",
            "--functions", "sphere,easom", "--algorithms", "savoa,voa", "--workers", "1"]
    main(args)
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 2 * 2 * 2
    assert all(json.loads(l)["fes"] == 500 for l in lines)
    main(args)
    assert "0 runs to execute" in capsys.readouterr().out
    main(["report", "--out", str(tmp_path)])
    report = (tmp_path / "REPORT.md").read_text()
    assert "SaVOA replication report" in report and (tmp_path / "summary.csv").exists()


def test_welch_from_stats():
    p = welch_from_stats(0.0, 1.0, 30, 0.0, 1.0, 30)
    assert p == pytest.approx(1.0)
    assert welch_from_stats(0, 0, 30, 0, 0, 30) == 1.0
    assert welch_from_stats(0.0, 0.1, 30, 1.0, 0.1, 30, alternative="less") < 1e-10


def test_audit_of_reported_tests_runs():
    assert len(audit_reported_tests()) == 2 + 8


def test_shifted_runs_skip_schwefel_2_26():
    tasks = build_tasks(["savoa"], ["sphere", "schwefel_2_26"], [10], 1, 100, True, 0)
    assert [t.function for t in tasks] == ["sphere"]


def test_impossible_reported_sd_is_flagged():
    from savoa.report import compare_to_reported
    s = {"mean": 5.0, "sd": 1.0, "n": 30, "median": 5.0}
    assert "impossible" in compare_to_reported(3.1223e-10, 8.0825e10, s)  # Table 5.9, Ackley VOA


def test_parametrised_savoa_names():
    a = make_algorithm("savoa[growth_reset=immediate;initial_delta=0.1;population_reset_size=50]", "sphere", 30)
    assert a.config.growth_reset == "immediate" and a.config.initial_delta == 0.1
    assert a.config.population_reset_size == 50
    with pytest.raises(TypeError):
        make_algorithm("savoa[not_a_field=1]", "sphere", 30)
