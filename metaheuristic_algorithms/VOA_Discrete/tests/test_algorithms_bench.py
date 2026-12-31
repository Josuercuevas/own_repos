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
                                      ("top", "p1.3.r"), ("pfsp", "ta001"), ("mkp", "mk5.100-00")])
def test_every_algorithm_runs_on_every_kind(kind, key):
    p = load(kind, key)
    for alg in ("dvoa", "ils", "ma", "sa", "lahc", "mls", "dvoa-nols"):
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
    from dvoa.algorithms import ABLATIONS
    p = load("qap", "had16")
    for name, switch in ABLATIONS.items():
        r = make(name).run(p, 300, np.random.default_rng(1))
        assert all(r.info["config"][k] == v for k, v in switch.items())
    assert make("dvoa-noint").run(p, 300, np.random.default_rng(1)).info["final_intensity"] == 1
    assert make("dvoa-nocoinf").run(p, 300, np.random.default_rng(1)).info["coinfections"] == 0
    assert make("dvoa").run(p, 300, np.random.default_rng(1)).info["coinfections"] > 0


def test_dvoa_records_dynamics_and_validates_options():
    p = load("qap", "had16")
    r = make("dvoa").run(p, 400, np.random.default_rng(2))
    assert r.evals == 400 and r.feasible
    dyn = r.info["dynamics"]
    # population, intensity, strong change >= 1; co-infection probability within its bounds
    assert dyn and all(d[1] >= 1 and d[2] >= 1 and d[3] >= 1 and 0.1 <= d[4] <= 0.9 for d in dyn)
    for bad in ({"p_recomb": 1.5}, {"p_min": 0.5}, {"adapt_rate": 0.0}, {"n_initial": 3, "n_strong": 3}):
        with pytest.raises(ValueError):
            DVOAConfig(**bad)


def test_adaptation_moves_the_coinfection_probability_and_noadapt_keeps_it():
    p = load("qap", "nug20")
    a = make("dvoa").run(p, 1500, np.random.default_rng(3))
    f = make("dvoa-noadapt").run(p, 1500, np.random.default_rng(3))
    assert len({round(d[4], 6) for d in a.info["dynamics"]}) > 1
    assert {d[4] for d in f.info["dynamics"]} == {0.5}


def test_basin_floor_raises_the_strong_change_after_fallbacks():
    """On QAP a 1-move change is undone by the swap local search; the basin floor raises the
    strong change of the viruses where that happens."""
    p = load("qap", "nug20")
    params = {"kick_strong": 1, "kick_common": 8, "use_coinfection": False}
    on = make("dvoa", params).run(p, 1500, np.random.default_rng(3))
    off = make("dvoa-nobasin", params).run(p, 1500, np.random.default_rng(3))
    assert on.info["basin_fallbacks"] > 0 and off.info["basin_fallbacks"] == 0
    assert max(d[3] for d in on.info["dynamics"]) > 1
    assert all(d[3] == 1 for d in off.info["dynamics"])


def test_immune_cull_keeps_strong_and_prefers_distinct_viruses():
    from dvoa.algorithms.base import Population
    from dvoa.algorithms.voa import DistanceCache, immune_cull
    p = load("qap", "had12")
    rng = np.random.default_rng(0)
    best = p.local_search(p.random_solution(rng))[0]
    pop = Population()
    pop.add(best, 0.0)
    clone = best.copy()
    clone[[0, 1]] = clone[[1, 0]]          # a near-copy of the best, second best quality
    pop.add(clone, 1.0)
    far = rng.permutation(p.size)          # a distinct virus of slightly worse quality
    pop.add(far, 2.0)
    for k in range(3, 6):
        pop.add(rng.permutation(p.size), float(k))
    immune_cull(pop, 4, 1, 1, 2, DistanceCache(p))
    kept = {x.tobytes() for x in pop.sols}
    assert len(pop) == 4 and best.tobytes() in kept and far.tobytes() in kept


def test_distances_are_zero_for_identical_and_symmetric():
    for kind, key in (("tsp", "eil51"), ("cvrp", "A-n32-k5"), ("qap", "had12"), ("gap", "c515-1"),
                      ("top", "p1.3.r"), ("pfsp", "ta001"), ("mkp", "mk5.100-00")):
        p = load(kind, key)
        rng = np.random.default_rng(1)
        a, b = p.random_solution(rng), p.random_solution(rng)
        assert p.distance(a, a) == 0.0
        assert 0.0 < p.distance(a, b) <= 1.0
        if kind in ("qap", "gap", "mkp"):
            assert p.distance(a, b) == p.distance(b, a)


def test_crossovers_return_valid_solutions_and_keep_identical_parents():
    for kind, key in (("tsp", "eil51"), ("cvrp", "A-n32-k5"), ("qap", "had12"), ("gap", "c515-1"),
                      ("top", "p1.3.r"), ("pfsp", "ta001"), ("mkp", "mk5.100-00")):
        p = load(kind, key)
        rng = np.random.default_rng(2)
        for _ in range(50):
            a, b = p.random_solution(rng), p.random_solution(rng)
            p.validate(p.crossover(a, b, rng))
        if kind in ("tsp", "qap", "gap", "mkp"):
            assert np.array_equal(p.crossover(a, a, rng), a)


def test_population_ties_newer_first():
    from dvoa.algorithms.base import Population
    pop = Population()
    for i, k in enumerate([3.0, 1.0, 3.0, 1.0, 2.0]):
        pop.add(np.array([i]), k)
    pop.sort(newer_first=True)
    assert [int(x[0]) for x in pop.sols] == [3, 1, 4, 2, 0]
    pop.sort()
    assert [int(x[0]) for x in pop.sols] == [3, 1, 4, 2, 0]  # stable: keeps the current order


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


def test_infeasible_counts_as_worst_in_per_problem_tests():
    d = stats._paired_differences(np.array([1.0, np.inf, 2.0, np.inf]), np.array([3.0, 1.0, np.inf, np.inf]))
    assert d[0] == -2.0 and d[1] > 2.0 and d[2] < -2.0 and d[3] == 0.0
    table = np.array([[1.0, 2.0, np.inf], [1.0, 3.0, 2.0], [0.5, 1.0, np.inf]])
    f = stats.friedman(table, ["dvoa", "x", "y"], "dvoa")
    assert f["instances"] == 3 and f["avg_rank"]["dvoa"] == 1.0
    assert f["avg_rank"]["y"] > f["avg_rank"]["x"]


def _row(alg, inst, value, feasible=True, evals=100):
    return {"task": {"algorithm": alg, "kind": "qap", "instance": inst, "max_evals": evals,
                     "base_seed": 1, "params": "{}"},
            "sense": "min", "best_value": value if feasible else None, "feasible": feasible,
            "best_known": 10.0, "best_known_status": "optimal",
            "gap_percent": 10.0 * (value - 10.0) if feasible else None,
            "seconds": 0.1, "best_solution": [0, 1, 2], "trace": []}


def test_report_sections_with_other_reference_and_infeasible_runs(tmp_path: Path):
    from dvoa.bench.report import write_report
    rows = []
    for inst in ("a", "b", "c"):
        for r in range(4):
            rows += [_row("dvoa", inst, 10 + r), _row("ils", inst, 11 + r), _row("ma", inst, 12 + r),
                     _row("mls", inst, 13 + r, feasible=(inst != "c" or r > 0)),
                     _row("dvoa-nols", inst, 20 + r), _row("ils-nols", inst, 21 + r)]
    text = write_report(rows, tmp_path).read_text()
    assert "without local search" in text and "`dvoa-nols` vs" in text
    assert "1 instances with an infeasible run" in text
    assert "[3/4 feasible]" in text


def test_report_refuses_mixed_budgets(tmp_path: Path):
    lines = [json.dumps(_row("dvoa", "a", 10, evals=e)) for e in (100, 200)]
    (tmp_path / "runs.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="different budgets"):
        bench_main(["report", "--out", str(tmp_path)])


def test_figures_from_a_small_results_folder(tmp_path):
    pytest.importorskip("matplotlib")
    from dvoa.bench.figures import make_all
    args = ["run", "--out", str(tmp_path), "--kinds", "qap", "--instances", "had12,had14",
            "--algorithms", "dvoa,ils,ma,sa,lahc,mls,dvoa-nocoinf,dvoa-noimmune", "--runs", "3", "--evals", "120", "--workers", "2"]
    bench_main(args)
    paths = make_all(tmp_path)
    names = {p.stem for p in paths}
    assert {"convergence", "ranks", "gap_ecdf", "ablation", "dynamics", "runtime"} <= names
    assert all(p.stat().st_size > 1000 for p in paths)
