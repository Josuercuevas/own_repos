"""Statistics used in the report.

* Per instance: two-sided Mann-Whitney U test between DVOA and each other algorithm on the 30
  final values, Holm-corrected over the comparisons of that instance; effect size: Vargha-Delaney
  A12 (probability that a DVOA run is better than a run of the other algorithm; 0.5 = equal).
* Per problem: Friedman test on the per-instance mean gaps to the reference value, average ranks,
  and Wilcoxon signed-rank tests of DVOA against each other algorithm over instances,
  Holm-corrected. Gaps make the instances comparable in scale.

All values are oriented so that lower is better before testing. An infeasible result is +inf, the
worst possible result: it ranks last in the Mann-Whitney and Friedman tests, and in the Wilcoxon
test (``_paired_differences``) a finite-vs-infinite pair counts as the largest difference.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Vargha-Delaney A12 for minimisation: P(X < Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    less = (x[:, None] < y[None, :]).sum()
    equal = (x[:, None] == y[None, :]).sum()
    return float((less + 0.5 * equal) / (len(x) * len(y)))


def mann_whitney(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        return 1.0
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def instance_comparison(values: Dict[str, Sequence[float]], ref: str, alpha: float = 0.05
                        ) -> Dict[str, Tuple[str, float, float]]:
    """For each algorithm other than ``ref``: (outcome for ref: '+' better, '-' worse, '=' no
    significant difference, Holm-adjusted p, A12 of ref vs it)."""
    others = [a for a in values if a != ref]
    raw = [mann_whitney(values[ref], values[a]) for a in others]
    adj = holm(raw) if others else []
    out = {}
    for a, p in zip(others, adj):
        eff = a12(values[ref], values[a])
        sym = "=" if not p < alpha else ("+" if eff > 0.5 else "-")
        out[a] = (sym, p, eff)
    return out


def _paired_differences(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x - y with +inf (infeasible) as the worst result: inf - inf = 0, and a pair with exactly
    one infinite value gets a difference larger in magnitude than every finite one."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xi, yi = np.isinf(x), np.isinf(y)
    d = np.zeros_like(x)
    both = ~xi & ~yi
    d[both] = x[both] - y[both]
    big = (np.abs(d[both]).max() if both.any() else 0.0) + 1.0
    d[xi & ~yi] = big
    d[~xi & yi] = -big
    return d


def friedman(table: np.ndarray, algorithms: Sequence[str], ref: str) -> Dict:
    """``table``: instances x algorithms, lower is better. Returns the Friedman statistic and p,
    average ranks, and Holm-adjusted Wilcoxon p-values of ``ref`` against the others."""
    n, k = table.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, table)
    out: Dict = {"instances": int(n), "avg_rank": dict(zip(algorithms, ranks.mean(0).round(3).tolist()))}
    if n >= 2 and k >= 3 and np.all(np.ptp(ranks, axis=1) == 0):
        out["friedman_stat"], out["friedman_p"] = 0.0, 1.0  # every instance tied
    elif n >= 2 and k >= 3:
        res = stats.friedmanchisquare(*table.T)
        out["friedman_stat"], out["friedman_p"] = float(res.statistic), float(res.pvalue)
    i = list(algorithms).index(ref)
    others = [j for j in range(k) if j != i]
    raw = []
    for j in others:
        d = _paired_differences(table[:, i], table[:, j])
        raw.append(1.0 if np.all(d == 0) else float(stats.wilcoxon(d).pvalue))
    adj = holm(raw) if raw else []
    out["wilcoxon_holm"] = {algorithms[j]: p for j, p in zip(others, adj)}
    out["better_mean_on"] = {algorithms[j]: int((table[:, i] < table[:, j]).sum()) for j in others}
    out["worse_mean_on"] = {algorithms[j]: int((table[:, i] > table[:, j]).sum()) for j in others}
    return out
