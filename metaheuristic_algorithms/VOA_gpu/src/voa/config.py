"""VOA parameters and the experimental settings of the dissertation.

One :class:`VOAConfig` is shared by both implementations (VOA on the CPU, VOA-GPU), so the two can
never run with different parameters by accident.

The tables below are transcribed by hand from the dissertation (Dissertation_v1.1); check them
against the original before quoting them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class VOAConfig:
    """Parameters of VOA (Dissertation Ch. 3; Liang & Cuevas 2016).

    Attributes:
        n_initial: viruses in the initial population; also the size the population is cut back
            to when it exceeds ``max_population`` (Sec. 3.3.3.2).
        n_strong: number of strong viruses (the best ones) in every replication.
        growth_rate_strong: children of every strong virus per replication.
        growth_rate_common: children of every common virus per replication.
        max_population: population cap.
    """

    n_initial: int = 50
    n_strong: int = 10
    growth_rate_strong: int = 8
    growth_rate_common: int = 2
    max_population: int = 1000

    def __post_init__(self) -> None:
        if min(self.n_initial, self.n_strong, self.growth_rate_strong, self.growth_rate_common) < 1:
            raise ValueError("all VOA parameters must be >= 1")
        if self.max_population < self.n_initial:
            raise ValueError("max_population must be >= n_initial")

    @classmethod
    def for_problem(cls, function: str, dim: int) -> "VOAConfig":
        """The DoE-tuned settings of the dissertation for one function and dimension
        (Tables 5.2, 5.5, 5.10); the defaults when the table has no entry."""
        settings = DOE_SETTINGS.get(dim, {}).get(function)
        if settings is None:
            return cls()
        n_strong, gs, gc = settings
        return cls(n_strong=n_strong, growth_rate_strong=gs, growth_rate_common=gc)


#: Function-evaluation budget per dimension (Sec. 5.3) and independent runs per experiment.
MAX_FES: Dict[int, int] = {30: 1_000_000, 100: 2_000_000, 1000: 5_000_000}
RUNS = 30

#: (n_strong, growth_rate_strong, growth_rate_common) of VOA per dimension and function,
#: Tables 5.2 (30D), 5.5 (100D) and 5.10 (1000D).
DOE_SETTINGS: Dict[int, Dict[str, Tuple[int, int, int]]] = {
    30: {
        "sphere": (10, 8, 2), "rosenbrock": (10, 8, 2), "schwefel_2_26": (10, 8, 8),
        "schwefel_2_21": (5, 2, 2), "schwefel_1_2": (5, 8, 2), "schwefel_2_22": (10, 2, 2),
        "ackley": (5, 8, 2), "levy": (10, 2, 2), "schaffer": (5, 2, 2), "griewank": (10, 8, 2),
        "rastrigin": (5, 2, 8), "weierstrass": (10, 8, 2), "elliptic": (10, 2, 2),
        "different_powers": (5, 2, 2), "drop_wave": (5, 2, 2), "easom": (10, 8, 2),
    },
    100: {
        "sphere": (10, 2, 2), "rosenbrock": (10, 8, 2), "schwefel_2_26": (30, 8, 8),
        "schwefel_2_21": (5, 8, 2), "schwefel_1_2": (5, 2, 2), "schwefel_2_22": (30, 8, 2),
        "ackley": (10, 2, 2), "levy": (5, 8, 2), "schaffer": (10, 2, 2), "griewank": (30, 2, 2),
        "rastrigin": (10, 2, 2), "weierstrass": (10, 2, 2), "elliptic": (30, 8, 2),
        "different_powers": (10, 8, 2), "drop_wave": (10, 8, 2), "easom": (5, 2, 2),
    },
    1000: {
        "sphere": (10, 8, 2), "rosenbrock": (10, 8, 2), "schwefel_2_26": (10, 8, 8),
        "schwefel_2_21": (10, 8, 2), "schwefel_1_2": (10, 8, 2), "schwefel_2_22": (10, 8, 2),
        "ackley": (5, 8, 2), "levy": (10, 8, 2), "schaffer": (10, 8, 2), "griewank": (10, 8, 2),
        "rastrigin": (10, 8, 8), "weierstrass": (10, 8, 2), "elliptic": (10, 8, 2),
        "different_powers": (10, 8, 2), "drop_wave": (10, 8, 2), "easom": (10, 8, 2),
    },
}

#: (mean, sd) of the absolute error of VOA over 30 runs reported in the dissertation,
#: Tables 5.3 (30D), 5.6 (100D) and 5.9 (1000D). Note: the 1000D Ackley SD reads 8.0825e+10 in the
#: transcription, which is inconsistent with its mean (3.1e-10): probably 8.0825e-10.
DISSERTATION_VOA: Dict[int, Dict[str, Tuple[float, float]]] = {
    30: {
        "sphere": (0.0, 0.0), "rosenbrock": (2.8662e01, 3.6658e-01), "schwefel_2_26": (6.2671e03, 5.5731e02),
        "schwefel_2_21": (0.0, 0.0), "schwefel_1_2": (0.0, 0.0), "schwefel_2_22": (0.0, 0.0),
        "ackley": (4.4409e-16, 2.1073e-18), "levy": (0.0, 0.0), "schaffer": (0.0, 0.0), "griewank": (0.0, 0.0),
        "rastrigin": (0.0, 0.0), "weierstrass": (0.0, 0.0), "elliptic": (0.0, 0.0),
        "different_powers": (0.0, 0.0), "drop_wave": (1.0626e-02, 2.3760e-02), "easom": (1.0, 0.0),
    },
    100: {
        "sphere": (0.0, 0.0), "rosenbrock": (9.8504e01, 4.3932e-01), "schwefel_2_26": (2.3715e04, 1.6080e03),
        "schwefel_2_21": (0.0, 0.0), "schwefel_1_2": (0.0, 0.0), "schwefel_2_22": (0.0, 0.0),
        "ackley": (3.4089e-14, 6.6640e-15), "levy": (7.3034e01, 1.7596e01), "schaffer": (0.0, 0.0),
        "griewank": (2.4623e-03, 6.6358e-03), "rastrigin": (0.0, 0.0), "weierstrass": (0.0, 0.0),
        "elliptic": (0.0, 0.0), "different_powers": (0.0, 0.0), "drop_wave": (9.4687e-01, 2.3760e-02),
        "easom": (1.0, 0.0),
    },
    1000: {
        "sphere": (0.0, 0.0), "rosenbrock": (9.9839e02, 1.1548e-01), "schwefel_2_26": (7.4911e04, 8.5270e03),
        "schwefel_2_21": (0.0, 0.0), "schwefel_1_2": (0.0, 0.0), "schwefel_2_22": (0.0, 0.0),
        "ackley": (3.1223e-10, 8.0825e10), "levy": (9.9110e02, 4.7214e01), "schaffer": (0.0, 0.0),
        "griewank": (0.0, 0.0), "rastrigin": (0.0, 0.0), "weierstrass": (0.0, 0.0), "elliptic": (0.0, 0.0),
        "different_powers": (0.0, 0.0), "drop_wave": (6.3755e-02, 6.8110e-02), "easom": (1.0, 0.0),
    },
}
