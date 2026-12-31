"""Readers for the benchmark libraries shipped in ``data/``.

Sources (see ``data/SOURCES.md``): TSPLIB, QAPLIB, CVRPLIB (Uchoa et al. set X; Augerat sets
A, B, P), OR-Library GAP, Yagiura's GAP types C/D/E and the Chao/Tsiligirides TOP sets.
"""
from __future__ import annotations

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
    """QAPLIB ``.sln``: n, optimal value, then the optimal permutation (1-based). Some files
    separate the permutation with commas."""
    t = Path(path).read_text().replace(",", " ").split()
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


def taillard_pfsp(time_seed: int, jobs: int, machines: int) -> np.ndarray:
    """Processing times (machines x jobs) of a Taillard (1993) flow-shop instance, generated by
    the procedure and time seed published with the instances (OR-Library flowshop2.txt)."""
    m_, a, b, c = 2147483647, 16807, 127773, 2836
    seed = int(time_seed)
    P = np.empty((machines, jobs), dtype=np.int64)
    for i in range(machines):
        for j in range(jobs):
            k = seed // b
            seed = a * (seed % b) - k * c
            if seed < 0:
                seed += m_
            P[i, j] = 1 + int(seed / m_ * 99)
    return P


def read_mknapcb(path: Path, index: int) -> Dict:
    """Problem ``index`` (0-based) of an OR-Library mknapcb file: n, m, optimum (0 if unknown),
    n profits, m rows of n weights, m capacities."""
    t = _tokens(path)
    count, pos = int(t[0]), 1
    for k in range(count):
        n, m = int(t[pos]), int(t[pos + 1])
        pos += 3
        size = n + m * n + m
        if k == index:
            v = np.array(t[pos:pos + size], dtype=float)
            return {"n": n, "m": m, "profit": v[:n], "weights": v[n:n + m * n].reshape(m, n),
                    "capacity": v[n + m * n:]}
        pos += size
    raise IndexError(f"{path.name} has {count} problems")
