"""Algorithms, budget accounting, reproducibility, statistics and the benchmark runner."""
import json
from pathlib import Path

import numpy as np
import pytest

from dvoa.algorithms import ALGORITHMS, Budget, DVOAConfig, make
from dvoa.bench import runner, stats, tune
from dvoa.bench.cli import main as bench_main
from dvoa.problems import Reference, load


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_reproducible_exact_budget_and_consistent_result(alg):
    p = load("qap", "had12")
    a = make(alg).run(p, 300, np.random.default_rng(5))
    b = make(alg).run(p, 300, np.random.default_rng(5))
    assert a.best_value == b.best_value and a.best_solution == b.best_solution
    assert a.evals == 300
    assert p.objective(np.array(a.best_solution)) == (a.best_value, True)
    assert all(t1[2] >= t2[2] for t1, t2 in zip(a.trace, a.trace[1:]))  # trace improves (min)


@pytest.mark.parametrize("kind,key", [("tsp", "eil51"), ("cvrp", "A-n32-k5"), ("gap", "c515-1"),
                                      ("top", "p1.3.r")])
def test_every_algorithm_runs_on_every_kind(kind, key):
    p = load(kind, key)
    for alg in ("dvoa", "ils", "ma", "mls", "dvoa-nols"):
        r = make(alg).run(p, 200, np.random.default_rng(0))
        assert r.feasible and r.evals == 200


def test_search_beats_random_restarts_on_a_hard_instance():
    p = load("qap", "kra30a")
    dvoa = [make("dvoa").run(p, 1500, np.random.default_rng(s)).best_value for s in range(4)]
    mls = [make("mls").run(p, 1500, np.random.default_rng(s)).best_value for s in range(4)]
    assert np.mean(dvoa) < np.mean(mls)


def test_budget_guard_detects_values_beyond_a_proven_optimum():
    p = load("qap", "had12")
    p.reference = Reference(1e9, "optimal", "fake")  # every feasible value beats it
    with pytest.raises(AssertionError, match="beats the proven optimum"):
        make("ils").run(p, 200, np.random.default_rng(0))


def test_budget_validation_and_config_validation():
    with pytest.raises(ValueError):
        Budget(load("qap", "had12"), 0)
    with pytest.raises(ValueError):
        DVOAConfig(n_initial=10, max_population=5)
    with pytest.raises(KeyError):
        make("nope")


def test_dvoa_ablation_switches():
    p = load("qap", "had16")
    r = make("dvoa-noint").run(p, 300, np.random.default_rng(1))
    assert r.info["config"]["use_intensity"] is False and r.info["final_intensity"] == 1
    r = make("dvoa-noav").run(p, 300, np.random.default_rng(1))
    assert r.info["config"]["use_antivirus"] is False


def test_task_seeds_are_stable_and_distinct():
    t = runner.Task("dvoa", "qap", "had12", 0, 100)
    assert t.seed_sequence().generate_state(2).tolist() == runner.Task("dvoa", "qap", "had12", 0, 100) \
        .seed_sequence().generate_state(2).tolist()
    states = {tuple(runner.Task(a, "qap", i, r, 100).seed_sequence().generate_state(2))
              for a in ("dvoa", "ils") for i in ("had12", "had16") for r in range(3)}
    assert len(states) == 12


def test_holm_and_a12():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.a12([1, 2], [3, 4]) == 1.0 and stats.a12([3], [3]) == 0.5
    cmp = stats.instance_comparison({"dvoa": [1.0] * 10, "x": [2.0] * 10, "y": [1.0] * 10}, "dvoa")
    assert cmp["x"][0] == "+" and cmp["y"][0] == "="


def test_tuning_selection_uses_average_rank():
    grid = tune.GRIDS["ils"]
    rows = []
    for inst, good in (("i1", 3), ("i2", 3)):
        for k, params in enumerate(grid):
            value = 10.0 if k == good else 20.0 + k
            rows.append({"task": {"algorithm": "ils", "kind": "qap", "instance": inst,
                                  "params": runner.params_json(params)},
                         "sense": "min", "best_value": value, "feasible": True})
    chosen = tune.select(rows)
    assert chosen["ils"]["qap"]["params"] == grid[3]


def test_cli_run_resume_and_report(tmp_path: Path):
    out = tmp_path / "bench"
    args = ["run", "--out", str(out), "--kinds", "qap", "--instances", "had12,had14",
            "--algorithms", "dvoa,ils,ma,mls", "--runs", "3", "--evals", "150", "--workers", "2"]
    bench_main(args)
    rows = runner.load_runs(out / "runs.jsonl")
    assert len(rows) == 24
    bench_main(args)  # resume: nothing new
    assert len(runner.load_runs(out / "runs.jsonl")) == 24
    bench_main(["report", "--out", str(out)])
    text = (out / "REPORT.md").read_text()
    assert "had12" in text and "had14" in text
    meta = json.loads((out / "metadata.json").read_text())
    assert len(meta) == 2 and meta[0]["numba"]
    # the same task executed again gives the same row (apart from timing)
    t = runner.Task(**rows[0]["task"])
    again = runner.execute(t)
    assert again["best_value"] == rows[0]["best_value"] and again["best_solution"] == rows[0]["best_solution"]
