"""Readers for the benchmark libraries and the registry of the instances shipped in ``data/``.

Sources (see ``data/SOURCES.md``): TSPLIB, QAPLIB, the Augerat A set (CVRP), OR-Library GAP
(gap1-gap12) and the Tsiligirides/Chao TOP sets.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DATA = Path(str(resources.files("dvoa"))) / "data"


def _tokens(path: Path) -> List[str]:
    return path.read_text().split()


# --------------------------------------------------------------------------- TSPLIB-style files
def read_tsplib(path: Path) -> Dict:
    """Coordinates (and CVRP demands/depot) from a TSPLIB-format file (TSP or CVRP)."""
    head: Dict[str, str] = {}
    coords, demand, depot = {}, {}, []
    section = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        if line.endswith("SECTION"):
            section = line
            continue
        if section is None and ":" in line:
            k, v = line.split(":", 1)
            head[k.strip().upper()] = v.strip()
            continue
        parts = line.split()
        if section == "NODE_COORD_SECTION":
            coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif section == "DEMAND_SECTION":
            demand[int(parts[0])] = int(parts[1])
        elif section == "DEPOT_SECTION":
            if int(parts[0]) != -1:
                depot.append(int(parts[0]))
    ids = sorted(coords)
    out = {
        "name": head.get("NAME", path.stem),
        "edge_weight_type": head["EDGE_WEIGHT_TYPE"],
        "coords": np.array([coords[i] for i in ids], dtype=float),
    }
    if demand:
        out["demand"] = np.array([demand[i] for i in ids], dtype=int)
        out["capacity"] = int(head["CAPACITY"])
        out["depot"] = ids.index(depot[0]) if depot else 0
    return out


def tsplib_distance(coords: np.ndarray, edge_weight_type: str, rounding: bool) -> np.ndarray:
    """Distance matrix of TSPLIB (Reinelt 1991, TSPLIB95 Sec. 2).

    ``rounding=True`` applies TSPLIB's integer rounding (the convention under which the
    published optimal values hold); ``rounding=False`` keeps the real-valued distance.
    """
    d = coords[:, None, :] - coords[None, :, :]
    sq = (d ** 2).sum(-1)
    if edge_weight_type == "EUC_2D":
        r = np.sqrt(sq)
        return np.floor(r + 0.5) if rounding else r
    if edge_weight_type == "CEIL_2D":
        r = np.sqrt(sq)
        return np.ceil(r) if rounding else r
    if edge_weight_type == "ATT":
        r = np.sqrt(sq / 10.0)
        if not rounding:
            return r
        t = np.floor(r + 0.5)
        return np.where(t < r, t + 1, t)
    raise ValueError(f"unsupported EDGE_WEIGHT_TYPE {edge_weight_type}")


# --------------------------------------------------------------------------- QAPLIB
def read_qaplib(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """QAPLIB ``.dat``: n, then matrix A (n x n), then matrix B (n x n)."""
    t = _tokens(path)
    n = int(t[0])
    vals = np.array(t[1: 1 + 2 * n * n], dtype=float)
    return vals[: n * n].reshape(n, n), vals[n * n:].reshape(n, n)


def read_qaplib_solution(path: Path) -> Tuple[float, np.ndarray]:
    """QAPLIB ``.sln``: n, optimal value, then the optimal permutation (1-based)."""
    t = _tokens(path)
    n = int(t[0])
    return float(t[1]), np.array(t[2: 2 + n], dtype=int) - 1


# --------------------------------------------------------------------------- OR-Library GAP
def read_orlib_gap(path: Path, index: int) -> Dict:
    """Problem ``index`` (1-based) of an OR-Library gapX.txt file.

    Format: P; then for each problem: m n, cost (m x n), resource (m x n), capacity (m).
    """
    t = [int(x) for x in _tokens(path)]
    P, pos = t[0], 1
    if not 1 <= index <= P:
        raise ValueError(f"{path.name} has {P} problems")
    for k in range(1, P + 1):
        m, n = t[pos], t[pos + 1]
        pos += 2
        cost = np.array(t[pos: pos + m * n], dtype=float).reshape(m, n)
        pos += m * n
        res = np.array(t[pos: pos + m * n], dtype=float).reshape(m, n)
        pos += m * n
        cap = np.array(t[pos: pos + m], dtype=float)
        pos += m
        if k == index:
            return {"profit": cost, "resource": res, "capacity": cap}
    raise AssertionError("unreachable")


def read_single_gap(path: Path) -> Dict:
    """One-problem GAP file (Yagiura's format): m n, cost (m x n), resource (m x n), capacity."""
    t = [int(x) for x in _tokens(path)]
    m, n = t[0], t[1]
    if len(t) != 2 + 2 * m * n + m:
        raise ValueError(f"{path.name}: expected {2 + 2 * m * n + m} numbers, found {len(t)}")
    cost = np.array(t[2: 2 + m * n], dtype=float).reshape(m, n)
    res = np.array(t[2 + m * n: 2 + 2 * m * n], dtype=float).reshape(m, n)
    return {"profit": cost, "resource": res, "capacity": np.array(t[2 + 2 * m * n:], dtype=float)}


# --------------------------------------------------------------------------- TOP (Chao format)
def read_top(path: Path) -> Dict:
    """Tsiligirides/Chao TOP file: ``n N``, ``m P``, ``tmax T``, then ``x y score`` lines.
    The first point is the start, the last point is the end."""
    lines = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    n_points, n_paths, tmax = int(lines[0][1]), int(lines[1][1]), float(lines[2][1])
    pts = np.array([[float(v) for v in ln[:3]] for ln in lines[3: 3 + n_points]])
    return {"coords": pts[:, :2], "score": pts[:, 2], "paths": n_paths, "tmax": tmax}


# --------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class InstanceInfo:
    key: str
    kind: str  # tsp | qap | cvrp | gap | top
    file: str
    best_known: Optional[float]
    best_known_source: str
    proven_optimal: bool = False  # True: best_known is a proven optimum (used for sanity checks)
    index: int = 1  # problem index inside multi-problem files (GAP)


def _qap_opt(name: str) -> float:
    """Optimal value recomputed from the permutation in the ``.sln`` file.

    QAPLIB solution files do not all use the same orientation (kra30a/kra30b list the inverse
    permutation of the had* files), and the value printed in kra32.sln (88900) disagrees with its
    own permutation, whose cost is 88700 (the value listed on the QAPLIB site). Both
    orientations are feasible solutions, so the smaller cost is the proven optimum."""
    A, B = read_qaplib(DATA / "qap" / f"{name}.dat")
    _, perm = read_qaplib_solution(DATA / "qap" / f"{name}.sln")
    costs = [float((A * B[np.ix_(p, p)]).sum()) for p in (perm, np.argsort(perm))]
    return min(costs)


_GAP_OPT = {  # OR-Library gapinfo.html, optimal values "when solved as maximisation problems"
    ("gap1", 1): 336, ("gap3", 2): 564, ("gap3", 5): 564, ("gap4", 1): 656, ("gap5", 1): 563,
    ("gap5", 3): 564, ("gap8", 1): 1133, ("gap8", 2): 1134, ("gap12", 1): 1451,
}
_GAP_NAME = {"gap1": "c515", "gap3": "c525", "gap4": "c530", "gap5": "c824", "gap8": "c848",
             "gap12": "c1060"}

INSTANCES: Dict[str, InstanceInfo] = {}


def _add(info: InstanceInfo) -> None:
    INSTANCES[info.key] = info


for _k, _v in {"bier127": 118282, "att48": 10628, "berlin52": 7542, "eil76": 538, "a280": 2579}.items():
    _add(InstanceInfo(_k, "tsp", f"tsp/{_k}.tsp", _v,
                      "TSPLIB optimal tour length (integer-rounded distances)", proven_optimal=True))
for _k in ("had12", "had16", "had20", "kra30a", "kra30b", "kra32"):
    _add(InstanceInfo(_k, "qap", f"qap/{_k}.dat", _qap_opt(_k), "QAPLIB .sln file", proven_optimal=True))
for _p in sorted((DATA / "cvrp").glob("*.vrp")):
    _comment = _p.read_text().split("COMMENT", 1)[1].split("\n", 1)[0]
    _opt = "Optimal value" in _comment
    _val = float(_comment.split("value:")[1].strip(" )"))
    _add(InstanceInfo(_p.stem, "cvrp", f"cvrp/{_p.name}", _val,
                      "file COMMENT, " + ("optimal" if _opt else "best value known when the file was written")
                      + " (integer-rounded distances)", proven_optimal=_opt))
for (_f, _i), _v in _GAP_OPT.items():
    _add(InstanceInfo(f"{_GAP_NAME[_f]}-{_i}", "gap", f"gap/{_f}.txt", _v,
                      "OR-Library gapinfo (maximisation)", proven_optimal=True, index=_i))
for _p in sorted((DATA / "top").glob("*.txt")):
    _add(InstanceInfo(_p.stem, "top", f"top/{_p.name}", None, "not recorded"))


def instance_path(info: InstanceInfo) -> Path:
    return DATA / info.file
