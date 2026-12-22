"""Values transcribed from the dissertation (Dissertation_v1.1, Chapter 5).

* ``VOA_SETTINGS[dim][function] = (n_strong, growth_rate_strong, growth_rate_common)``
  from Tables 5.2 (30D), 5.5 (100D) and 5.10 (1000D).
* ``REPORTED[dim][function] = (voa_mean, voa_sd, savoa_mean, savoa_sd)`` of the absolute
  error |F(x) - F(x*)| over 30 runs, from Tables 5.3 (30D), 5.6 (100D) and 5.9 (1000D).
* ``REPORTED_SIGNIFICANT[dim]``: functions the dissertation reports as significantly different
  (p = 0.000) in Tables 5.4 / 5.7 / 5.8 and SaVOA/tables.xlsx, with the alternative hypothesis.

Transcribed by hand from rendered PDF pages; double-check against the original before quoting.
"""
from typing import Dict, Tuple

FUNCTION_ORDER = (
    "sphere", "rosenbrock", "schwefel_2_26", "schwefel_2_21", "schwefel_1_2", "schwefel_2_22",
    "ackley", "levy", "schaffer", "griewank", "rastrigin", "weierstrass", "elliptic",
    "different_powers", "drop_wave", "easom",
)

# Stopping criterion of each problem size (Sec. 5.3) and number of independent runs.
MAX_FES = {30: 1_000_000, 100: 2_000_000, 1000: 5_000_000}
RUNS = 30

_S = Tuple[int, int, int]
VOA_SETTINGS: Dict[int, Dict[str, _S]] = {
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

_R = Tuple[float, float, float, float]
REPORTED: Dict[int, Dict[str, _R]] = {
    30: {
        "sphere": (0.0, 0.0, 7.3304e-61, 3.9322e-60),
        "rosenbrock": (2.8662e01, 3.6658e-01, 2.4675e01, 1.4280e00),
        "schwefel_2_26": (6.2671e03, 5.5731e02, 2.7379e03, 1.4160e03),
        "schwefel_2_21": (0.0, 0.0, 1.0544e-13, 4.2815e-13),
        "schwefel_1_2": (0.0, 0.0, 0.0, 0.0),
        "schwefel_2_22": (0.0, 0.0, 3.5106e-114, 1.8784e-113),
        "ackley": (4.4409e-16, 2.1073e-18, 2.8422e-15, 7.9936e-16),
        "levy": (0.0, 0.0, 0.0, 0.0),
        "schaffer": (0.0, 0.0, 2.5568e-10, 1.2945e-09),
        "griewank": (0.0, 0.0, 3.4695e-01, 3.0541e-01),
        "rastrigin": (0.0, 0.0, 0.0, 0.0),
        "weierstrass": (0.0, 0.0, 0.0, 0.0),
        "elliptic": (0.0, 0.0, 6.3036e-33, 3.1177e-32),
        "different_powers": (0.0, 0.0, 0.0, 0.0),
        "drop_wave": (1.0626e-02, 2.3760e-02, 6.8771e-02, 2.7014e-02),
        "easom": (1.0, 0.0, 1.7655e-01, 3.6886e-01),
    },
    100: {
        "sphere": (0.0, 0.0, 9.1012e-39, 1.3659e-39),
        "rosenbrock": (9.8504e01, 4.3932e-01, 8.8024e01, 9.9607e00),
        "schwefel_2_26": (2.3715e04, 1.6080e03, 1.4221e04, 5.8016e03),
        "schwefel_2_21": (0.0, 0.0, 3.4231e-10, 1.6245e-10),
        "schwefel_1_2": (0.0, 0.0, 0.0, 0.0),
        "schwefel_2_22": (0.0, 0.0, 9.4852e-140, 5.0762e-139),
        "ackley": (3.4089e-14, 6.6640e-15, 3.4639e-15, 1.0658e-15),
        "levy": (7.3034e01, 1.7596e01, 5.5961e00, 2.1559e01),
        "schaffer": (0.0, 0.0, 1.0638e-07, 1.0864e-08),
        "griewank": (2.4623e-03, 6.6358e-03, 9.8705e-01, 2.2364e-02),
        "rastrigin": (0.0, 0.0, 0.0, 0.0),
        "weierstrass": (0.0, 0.0, 0.0, 0.0),
        "elliptic": (0.0, 0.0, 3.5015e-14, 1.6589e-13),
        "different_powers": (0.0, 0.0, 0.0, 0.0),
        "drop_wave": (9.4687e-01, 2.3760e-02, 7.5198e-01, 7.7868e-02),
        "easom": (1.0, 0.0, 3.2654e-01, 5.8824e-01),
    },
    1000: {
        "sphere": (0.0, 0.0, 0.0, 0.0),
        "rosenbrock": (9.9839e02, 1.1548e-01, 9.6836e02, 1.2975e-01),
        "schwefel_2_26": (7.4911e04, 8.5270e03, 5.9651e04, 1.2880e04),
        "schwefel_2_21": (0.0, 0.0, 4.6474e-09, 7.3273e-10),
        "schwefel_1_2": (0.0, 0.0, 0.0, 0.0),
        "schwefel_2_22": (0.0, 0.0, 4.2426e-44, 0.0),
        "ackley": (3.1223e-10, 8.0825e10, 4.8461e-11, 7.9536e-11),
        "levy": (9.9110e02, 4.7214e01, 9.6259e02, 1.6225e01),
        "schaffer": (0.0, 0.0, 2.0477e-06, 1.1120e-07),
        "griewank": (0.0, 0.0, 4.5521e-01, 3.6469e-01),
        "rastrigin": (0.0, 0.0, 2.2365e-21, 3.5143e-21),
        "weierstrass": (0.0, 0.0, 0.0, 0.0),
        "elliptic": (0.0, 0.0, 2.2365e-11, 1.1120e-11),
        "different_powers": (0.0, 0.0, 0.0, 0.0),
        "drop_wave": (6.3755e-02, 6.8110e-02, 2.0462e-04, 2.1538e-04),
        "easom": (1.0, 0.0, 1.0, 0.0),
    },
}

# 30D, Table 5.4 / tables.xlsx sheet "30D": reported p = 0.000 and direction of Ha.
REPORTED_SIGNIFICANT_30D = {
    "rosenbrock": "VOA > SaVOA", "schwefel_2_26": "VOA > SaVOA", "schwefel_2_21": "VOA < SaVOA",
    "ackley": "VOA < SaVOA", "schaffer": "VOA < SaVOA", "griewank": "VOA < SaVOA",
    "drop_wave": "VOA < SaVOA", "easom": "VOA > SaVOA",
}
