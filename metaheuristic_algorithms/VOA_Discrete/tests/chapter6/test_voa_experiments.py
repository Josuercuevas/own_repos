import json

import numpy as np
import pytest

from dvoa.chapter6 import DiscreteVOA, Evaluator, VOAConfig, solve
from dvoa.chapter6.audit import audit_reported
from dvoa.chapter6.evaluator import BudgetExhausted
from dvoa.chapter6.experiments import Task, build_tasks, candidate_instances, main
from dvoa.chapter6.problems import make_problem
from dvoa.chapter6.reference import METHODS, PROBLEMS, REPORTED


def test_evaluator_budget_and_best_tracking():
    p = make_problem("had12")
    ev = Evaluator(p, 10)
    rng = np.random.default_rng(0)
    P = np.argsort(rng.random((10, p.n)), axis=1)
    keys = ev.evaluate(P)
    assert ev.fes == 10 and ev.remaining == 0
    assert ev.best_value == p.evaluate(P)[0].min() == keys.min()
    assert ev.trace[-1] == (10, ev.best_value)
    with pytest.raises(BudgetExhausted):
        ev.evaluate(P[:1])


def test_evaluator_infeasible_ranks_below_feasible_and_max_sense():
    p = make_problem("c515-1")
    rng = np.random.default_rng(1)
    P = np.argsort(rng.random((300, p.n)), axis=1)
    ev = Evaluator(p, 300)
    keys = ev.evaluate(P)
    value, pen = p.evaluate(P)
    assert keys[pen > 0].min() > keys[pen == 0].max()
    assert ev.best_value == value[pen == 0].max()


def test_evaluator_refuses_values_beating_a_proven_optimum():
    p = make_problem("had12")
    p.best_known = 1e9  # corrupt the reference on purpose: every tour now "beats" the optimum
    with pytest.raises(AssertionError):
        Evaluator(p, 5).evaluate(np.arange(p.n)[None])


@pytest.mark.parametrize("enc", METHODS + ("opt-corrected", "newton-mass"))
def test_runs_are_deterministic_and_use_the_exact_budget(enc):
    a = solve("had12", enc, 3000, seed=7)
    b = solve("had12", enc, 3000, seed=7)
    assert a.best_value == b.best_value and a.best_perm == b.best_perm
    assert a.fes == 3000
    assert a.best_value >= a.best_known


def test_best_perm_reproduces_best_value():
    for inst in ("berlin52", "A-n32-k5", "c515-1", "p1.2.c"):
        r = solve(inst, "swap", 2000, seed=3)
        p = make_problem(inst)
        if r.best_perm is not None:
            assert np.isclose(p.evaluate(np.array([r.best_perm]))[0][0], r.best_value)


def test_search_improves_on_random_sampling():
    p = make_problem("had16")
    rng = np.random.default_rng(0)
    random_best = p.evaluate(np.argsort(rng.random((20000, p.n)), axis=1))[0].min()
    assert solve("had16", "opt-corrected", 20000, seed=0).best_value < random_best


def test_gap_profit_rule_is_available():
    p = make_problem("c515-1", gap_rule="profit")
    assert p.rule == "profit"
    with pytest.raises(ValueError):
        make_problem("c515-1", gap_rule="nope")


def test_config_validation():
    with pytest.raises(ValueError):
        VOAConfig(n_initial=0)
    with pytest.raises(ValueError):
        VOAConfig(n_initial=60, max_population=50)


def test_reference_tables_are_complete():
    for m in METHODS:
        for p in PROBLEMS:
            assert len(REPORTED[m][p]) == 5 and all(len(t) == 3 for t in REPORTED[m][p])


def test_audit_finds_the_impossible_cells():
    imp = {(f.method, f.problem, f.instance) for f in audit_reported() if f.severity == "impossible"}
    assert imp == {("newton", "cvrp", 5), ("newton", "qap", 1), ("opt", "cvrp", 2), ("opt", "cvrp", 3)}


def test_seeds_are_stable_and_distinct():
    t = Task("swap", "had12", 0, 1000, "real", 1)
    assert t.seed_sequence().generate_state(4).tolist() == Task("swap", "had12", 0, 1000, "real", 1) \
        .seed_sequence().generate_state(4).tolist()
    states = {tuple(x.seed_sequence().generate_state(2)) for x in build_tasks(
        ["swap", "opt"], ["had12", "had16"], 5, 1000, "real", 1)}
    assert len(states) == 20


def test_candidate_instances_cover_four_problems():
    assert len(candidate_instances(("tsp", "cvrp", "qap", "gap"))) == 20


def test_cli_end_to_end_and_resume(tmp_path, capsys):
    args = ["run", "--out", str(tmp_path), "--methods", "swap,opt", "--instances", "had12,c515-1",
            "--runs", "2", "--max-fes", "500", "--workers", "2"]
    main(args)
    rows = [json.loads(x) for x in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and all(r["fes"] == 500 for r in rows)
    main(args)  # resume: nothing new
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 8
    main(["report", "--out", str(tmp_path)])
    rep = (tmp_path / "REPORT.md").read_text()
    assert "had12" in rep and "Consistency checks" in rep
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "metadata.json").exists()
    # one run, repeated from its task alone, gives the same result
    from dvoa.chapter6.experiments import execute
    again = execute(Task(**rows[0]["task"]))
    assert again["best_value"] == rows[0]["best_value"]


def test_trace_is_exact_at_each_checkpoint():
    p = make_problem("had12")
    rng = np.random.default_rng(5)
    P = np.argsort(rng.random((300, p.n)), axis=1)
    vals = p.evaluate(P)[0]
    ev = Evaluator(p, 300)
    ev.evaluate(P[:120])
    ev.evaluate(P[120:])
    for fe, best in ev.trace:
        assert best == vals[:fe].min()


def test_load_runs_ignores_a_truncated_last_line(tmp_path):
    from dvoa.chapter6.experiments import load_runs
    f = tmp_path / "runs.jsonl"
    f.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
    assert load_runs(f) == [{"a": 1}, {"a": 2}]


def test_metadata_keeps_every_invocation(tmp_path):
    for inst in ("had12", "c515-1"):
        main(["run", "--out", str(tmp_path), "--methods", "swap", "--instances", inst,
              "--runs", "1", "--max-fes", "200", "--workers", "1"])
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert len(meta) == 2 and "c515-1" in meta[1]["command"] + str(meta[1]["arguments"])


def test_report_refuses_mixed_seeds():
    from dvoa.chapter6.report import summarise
    rows = [{"task": {"method": "swap", "instance": "had12", "max_fes": 10, "distance": "real", "base_seed": s},
             "best_value": 1.0, "gap_percent": 0.0, "best_known": 1.0, "sense": "min", "seconds": 0.1}
            for s in (1, 2)]
    with pytest.raises(ValueError):
        summarise(rows)
