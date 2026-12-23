"""VOA settings and results from the dissertation (Dissertation_v1.1).

* ``VOA_SETTINGS[dim][function] = (n_strong, growth_rate_strong, growth_rate_common)``: the DoE
  settings of VOA from Tables 5.2 (30D), 5.5 (100D) and 5.10 (1000D).
* ``REPORTED_VOA[dim][function] = (mean, sd)`` of the absolute error |F(x) - F(x*)| of VOA over 30
  runs, from Tables 5.3 (30D), 5.6 (100D) and 5.9 (1000D).
* ``MAX_FES``: stopping criterion of each problem size (Sec. 5.3); ``RUNS``: independent runs.

Transcribed by hand from rendered PDF pages; double-check against the original before quoting.
"""
from typing import Dict, Tuple

FUNCTION_ORDER = ('sphere', 'rosenbrock', 'schwefel_2_26', 'schwefel_2_21', 'schwefel_1_2', 'schwefel_2_22', 'ackley', 'levy', 'schaffer', 'griewank', 'rastrigin', 'weierstrass', 'elliptic', 'different_powers', 'drop_wave', 'easom')

MAX_FES = {30: 1000000, 100: 2000000, 1000: 5000000}
RUNS = 30

VOA_SETTINGS: Dict[int, Dict[str, Tuple[int, int, int]]] = {
    30: {
        'sphere': (10, 8, 2),
        'rosenbrock': (10, 8, 2),
        'schwefel_2_26': (10, 8, 8),
        'schwefel_2_21': (5, 2, 2),
        'schwefel_1_2': (5, 8, 2),
        'schwefel_2_22': (10, 2, 2),
        'ackley': (5, 8, 2),
        'levy': (10, 2, 2),
        'schaffer': (5, 2, 2),
        'griewank': (10, 8, 2),
        'rastrigin': (5, 2, 8),
        'weierstrass': (10, 8, 2),
        'elliptic': (10, 2, 2),
        'different_powers': (5, 2, 2),
        'drop_wave': (5, 2, 2),
        'easom': (10, 8, 2),
    },
    100: {
        'sphere': (10, 2, 2),
        'rosenbrock': (10, 8, 2),
        'schwefel_2_26': (30, 8, 8),
        'schwefel_2_21': (5, 8, 2),
        'schwefel_1_2': (5, 2, 2),
        'schwefel_2_22': (30, 8, 2),
        'ackley': (10, 2, 2),
        'levy': (5, 8, 2),
        'schaffer': (10, 2, 2),
        'griewank': (30, 2, 2),
        'rastrigin': (10, 2, 2),
        'weierstrass': (10, 2, 2),
        'elliptic': (30, 8, 2),
        'different_powers': (10, 8, 2),
        'drop_wave': (10, 8, 2),
        'easom': (5, 2, 2),
    },
    1000: {
        'sphere': (10, 8, 2),
        'rosenbrock': (10, 8, 2),
        'schwefel_2_26': (10, 8, 8),
        'schwefel_2_21': (10, 8, 2),
        'schwefel_1_2': (10, 8, 2),
        'schwefel_2_22': (10, 8, 2),
        'ackley': (5, 8, 2),
        'levy': (10, 8, 2),
        'schaffer': (10, 8, 2),
        'griewank': (10, 8, 2),
        'rastrigin': (10, 8, 8),
        'weierstrass': (10, 8, 2),
        'elliptic': (10, 8, 2),
        'different_powers': (10, 8, 2),
        'drop_wave': (10, 8, 2),
        'easom': (10, 8, 2),
    },
}

REPORTED_VOA: Dict[int, Dict[str, Tuple[float, float]]] = {
    30: {
        'sphere': (0.0, 0.0),
        'rosenbrock': (28.662, 0.36658),
        'schwefel_2_26': (6267.1, 557.31),
        'schwefel_2_21': (0.0, 0.0),
        'schwefel_1_2': (0.0, 0.0),
        'schwefel_2_22': (0.0, 0.0),
        'ackley': (4.4409e-16, 2.1073e-18),
        'levy': (0.0, 0.0),
        'schaffer': (0.0, 0.0),
        'griewank': (0.0, 0.0),
        'rastrigin': (0.0, 0.0),
        'weierstrass': (0.0, 0.0),
        'elliptic': (0.0, 0.0),
        'different_powers': (0.0, 0.0),
        'drop_wave': (0.010626, 0.02376),
        'easom': (1.0, 0.0),
    },
    100: {
        'sphere': (0.0, 0.0),
        'rosenbrock': (98.504, 0.43932),
        'schwefel_2_26': (23715.0, 1608.0),
        'schwefel_2_21': (0.0, 0.0),
        'schwefel_1_2': (0.0, 0.0),
        'schwefel_2_22': (0.0, 0.0),
        'ackley': (3.4089e-14, 6.664e-15),
        'levy': (73.034, 17.596),
        'schaffer': (0.0, 0.0),
        'griewank': (0.0024623, 0.0066358),
        'rastrigin': (0.0, 0.0),
        'weierstrass': (0.0, 0.0),
        'elliptic': (0.0, 0.0),
        'different_powers': (0.0, 0.0),
        'drop_wave': (0.94687, 0.02376),
        'easom': (1.0, 0.0),
    },
    1000: {
        'sphere': (0.0, 0.0),
        'rosenbrock': (998.39, 0.11548),
        'schwefel_2_26': (74911.0, 8527.0),
        'schwefel_2_21': (0.0, 0.0),
        'schwefel_1_2': (0.0, 0.0),
        'schwefel_2_22': (0.0, 0.0),
        'ackley': (3.1223e-10, 80825000000.0),
        'levy': (991.1, 47.214),
        'schaffer': (0.0, 0.0),
        'griewank': (0.0, 0.0),
        'rastrigin': (0.0, 0.0),
        'weierstrass': (0.0, 0.0),
        'elliptic': (0.0, 0.0),
        'different_powers': (0.0, 0.0),
        'drop_wave': (0.063755, 0.06811),
        'easom': (1.0, 0.0),
    },
}
