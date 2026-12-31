"""Benchmark problems: ``load(kind, key)`` builds a problem from the vendored data files.

Reference (best known) values come from ``data/bks.csv``; their sources are listed there and in
``data/SOURCES.md``.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

from ..instances import DATA, read_mknapcb, read_orlib_gap, read_single_gap, taillard_pfsp
from .base import Problem, Reference
from .cvrp import CVRP
from .gap import GAP
from .mkp import MKP
from .pfsp import PFSP
from .qap import QAP
from .top import TOP
from .tsp import TSP

KINDS = ("tsp", "cvrp", "qap", "gap", "top", "pfsp", "mkp")
SENSE = {"tsp": "min", "cvrp": "min", "qap": "min", "top": "max", "pfsp": "min", "mkp": "max"}

__all__ = ["Problem", "Reference", "TSP", "CVRP", "QAP", "GAP", "TOP", "PFSP", "MKP", "KINDS", "load",
           "available", "reference"]


@lru_cache(maxsize=None)
def _bks() -> Dict[Tuple[str, str], Reference]:
    path = DATA / "bks.csv"
    out: Dict[Tuple[str, str], Reference] = {}
    if not path.exists():
        return out
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            v = row["value"].strip()
            out[(row["kind"], row["key"])] = Reference(float(v) if v else None,
                                                       row["status"].strip() or "unknown",
                                                       row["source"].strip())
    return out


def reference(kind: str, key: str) -> Reference:
    return _bks().get((kind, key), Reference(None))


@lru_cache(maxsize=None)
def _gap_index() -> Dict[str, Tuple[Path, int, str]]:
    """key -> (file, problem index, sense). gap1-12 are maximisation problems (c515-1 style
    keys); gapa-gapd are minimisation problems (a05100 style keys, as in Chu & Beasley 1997)."""
    out: Dict[str, Tuple[Path, int, str]] = {}
    for path in sorted((DATA / "gap").glob("gap*.txt")):
        stem = path.stem
        tokens = path.read_text().split()
        P, pos = int(tokens[0]), 1
        letter = re.fullmatch(r"gap([a-d])", stem)
        for k in range(1, P + 1):
            m, n = int(tokens[pos]), int(tokens[pos + 1])
            pos += 2 + 2 * m * n + m
            if letter:
                out[f"{letter.group(1)}{m:02d}{n}"] = (path, k, "min")
            else:
                out[f"c{m}{n}-{k}"] = (path, k, "max")
    # Yagiura's single-problem files (types C, D, E; minimisation). c/d *100 and *200 are
    # identical to problems in gapc/gapd (checked when they were added); the key is the same.
    for path in sorted((DATA / "gap").iterdir()):
        if re.fullmatch(r"[cde]\d{5,6}", path.name):
            out[path.name] = (path, 0, "min")
    return out


@lru_cache(maxsize=None)
def _pfsp_index() -> Dict[str, Tuple[int, int, int]]:
    """Taillard flow-shop instances: key -> (jobs, machines, time seed)."""
    with open(DATA / "pfsp" / "taillard.csv", newline="") as fh:
        return {r["key"]: (int(r["jobs"]), int(r["machines"]), int(r["time_seed"])) for r in csv.DictReader(fh)}


@lru_cache(maxsize=None)
def _mkp_index() -> Dict[str, Tuple[Path, int]]:
    """Chu & Beasley instances: key ``mk{m}.{n}-{kk}`` -> (file, index), as named in mkcbres.txt."""
    out: Dict[str, Tuple[Path, int]] = {}
    for path in sorted((DATA / "mkp").glob("mknapcb*.txt")):
        t = path.read_text().split()
        count, pos = int(t[0]), 1
        for k in range(count):
            n, m = int(t[pos]), int(t[pos + 1])
            out[f"mk{m}.{n}-{k:02d}"] = (path, k)
            pos += 3 + n + m * n + m
    return out


def available(kind: str) -> List[str]:
    """Instance keys of a kind that have a data file."""
    if kind == "gap":
        return sorted(_gap_index())
    if kind == "pfsp":
        return sorted(_pfsp_index())
    if kind == "mkp":
        return sorted(_mkp_index())
    ext = {"tsp": ".tsp", "cvrp": ".vrp", "qap": ".dat", "top": ".txt"}[kind]
    return sorted(p.name[: -len(ext)] for p in (DATA / kind).glob("*" + ext))


def load(kind: str, key: str) -> Problem:
    ref = reference(kind, key)
    if kind == "tsp":
        return TSP(key, DATA / "tsp" / f"{key}.tsp", ref)
    if kind == "cvrp":
        return CVRP(key, DATA / "cvrp" / f"{key}.vrp", ref)
    if kind == "qap":
        return QAP(key, DATA / "qap" / f"{key}.dat", ref)
    if kind == "top":
        return TOP(key, DATA / "top" / f"{key}.txt", ref)
    if kind == "gap":
        if key not in _gap_index():
            raise KeyError(f"unknown GAP instance {key}")
        path, index, sense = _gap_index()[key]
        d = read_orlib_gap(path, index) if index else read_single_gap(path)
        return GAP(key, d["profit"], d["resource"], d["capacity"], sense, ref)
    if kind == "pfsp":
        if key not in _pfsp_index():
            raise KeyError(f"unknown PFSP instance {key}")
        n, m, seed = _pfsp_index()[key]
        return PFSP(key, taillard_pfsp(seed, n, m), ref)
    if kind == "mkp":
        if key not in _mkp_index():
            raise KeyError(f"unknown MKP instance {key}")
        path, index = _mkp_index()[key]
        d = read_mknapcb(path, index)
        return MKP(key, d["profit"], d["weights"], d["capacity"], ref)
    raise KeyError(f"unknown problem kind {kind!r}; expected one of {KINDS}")
