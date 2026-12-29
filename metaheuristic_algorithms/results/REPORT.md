# VOA-GPU vs. VOA

Baseline: **VOA**, the original algorithm (NumPy, one run per CPU process; result set `VOA`). Compared: **VOA-GPU**, the same algorithm batched on a PyTorch device (result sets `VOA-GPU-<device>-<dtype>`).

Error = |F(x) − F(x*)| of the best evaluated solution. Tests use the CEC convention (errors < 1e-08 count as solved and are set to 1e-08). Two-sided Mann–Whitney U, Holm-corrected over all comparisons of a result set, α = 0.05. A12 < 0.5 means smaller errors than the VOA. '=' means no significant difference, which is the expected outcome: the same algorithm, implemented differently.

## Overview

| Result set | Dim | Instances | Functions | = | better | worse | both always solved | replications (VOA-GPU / VOA) | speed-up of total time |
|---|---|---|---|---|---|---|---|---|---|
| IPOP-CMA-ES | 30 | standard, 1,000,000 FEs | 16 | 11 | 3 | 2 | 9 | 3.702 | ×0.4 |
| IPOP-CMA-ES | 30 | shifted, 1,000,000 FEs | 15 | 1 | 14 | 0 | 0 | 3.467 | ×0.3 |
| IPOP-CMA-ES | 100 | standard, 2,000,000 FEs | 16 | 9 | 3 | 4 | 7 | 10.696 | ×0.1 |
| IPOP-CMA-ES-GPU-cuda-float64 | 30 | standard, 1,000,000 FEs | 16 | 16 | 0 | 0 | 12 | 1.003 | ×1.5 |
| IPOP-CMA-ES-GPU-cuda-float64 | 30 | shifted, 1,000,000 FEs | 15 | 15 | 0 | 0 | 11 | 0.997 | ×2.1 |
| IPOP-CMA-ES-GPU-cuda-float64 | 100 | standard, 2,000,000 FEs | 16 | 16 | 0 | 0 | 8 | 0.953 | ×6.5 |

Replications (VOA-GPU / VOA): mean over the functions of the ratio of the mean number of replications per run; 1.000 means identical population dynamics. Speed-up of total time: total seconds of the VOA / total seconds of the result set (batched seconds per run = batch wall time / runs in the batch).

## IPOP-CMA-ES — 30D, standard, 1,000,000 FEs

| Function | Diss. VOA mean | VOA mean (sd) | solved | VOA-GPU mean (sd) | solved | p (Holm) | A12 | verdict | replications VOA / VOA-GPU | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 0 | 0 (0) | 100% | 2.13e-15 (9.23e-16) | 100% | 1.000 | 0.50 negligible | = | 1783 / 2917 | ×0.4 |
| rosenbrock | 2.87e+01 | 2.86e+01 (6.21e-01) | 0% | 6.14e-15 (2.67e-15) | 100% | 0.000 | 0.00 large | better | 1789 / 10809 | ×0.2 |
| schwefel_2_26 | 6.27e+03 | 5.89e+03 (8.10e+02) | 0% | 3.21e-12 (9.17e-13) | 100% | 0.000 | 0.00 large | better | 530 / 4774 | ×0.4 |
| schwefel_2_21 | 0 | 3.87e-310 (0) | 100% | 4.77e-11 (8.36e-12) | 100% | 1.000 | 0.50 negligible | = | 2856 / 6099 | ×0.3 |
| schwefel_1_2 | 0 | 0 (0) | 100% | 8.65e-15 (2.86e-15) | 100% | 1.000 | 0.50 negligible | = | 2138 / 4184 | ×0.4 |
| schwefel_2_22 | 0 | 1.57e-314 (0) | 100% | 5.46e-11 (7.27e-12) | 100% | 1.000 | 0.50 negligible | = | 2535 / 3852 | ×0.4 |
| ackley | 4.44e-16 | 4.44e-16 (0) | 100% | 3.18e-11 (3.21e-12) | 100% | 1.000 | 0.50 negligible | = | 2131 / 3527 | ×0.4 |
| levy | 0 | 2.33e+00 (2.68e-01) | 0% | 1.39e-14 (1.28e-14) | 100% | 0.000 | 0.00 large | better | 2535 / 3141 | ×0.5 |
| schaffer | 0 | 0 (0) | 100% | 9.37e+00 (1.80e+00) | 0% | 0.000 | 1.00 large | worse | 2837 / 33765 | ×0.1 |
| griewank | 0 | 0 (0) | 100% | 4.60e-15 (2.58e-15) | 100% | 1.000 | 0.50 negligible | = | 1770 / 3065 | ×0.5 |
| rastrigin | 0 | 0 (0) | 100% | 1.41e-03 (4.76e-03) | 87% | 0.880 | 0.57 small | = | 564 / 3675 | ×0.4 |
| weierstrass | 0 | 0 (0) | 100% | 1.45e-10 (6.30e-11) | 100% | 1.000 | 0.50 negligible | = | 1773 / 4363 | ×0.5 |
| elliptic | 0 | 0 (0) | 100% | 2.50e-15 (1.20e-15) | 100% | 1.000 | 0.50 negligible | = | 2570 / 8066 | ×0.3 |
| different_powers | 0 | 0 (0) | 100% | 1.74e-12 (6.62e-13) | 100% | 1.000 | 0.50 negligible | = | 2862 / 12368 | ×0.3 |
| drop_wave | 1.06e-02 | 0 (0) | 100% | 8.97e-02 (3.71e-02) | 0% | 0.000 | 1.00 large | worse | 2842 / 10877 | ×0.2 |
| easom | 1.00e+00 | 1.00e+00 (0) | 0% | 1.00e+00 (0) | 0% | 1.000 | 0.50 negligible | = | 1770 / 266 | ×0.8 |

## IPOP-CMA-ES — 30D, shifted, 1,000,000 FEs

| Function | Diss. VOA mean | VOA mean (sd) | solved | VOA-GPU mean (sd) | solved | p (Holm) | A12 | verdict | replications VOA / VOA-GPU | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | – | 1.88e+04 (4.76e+03) | 0% | 2.05e-15 (7.53e-16) | 100% | 0.000 | 0.00 large | better | 1785 / 3078 | ×0.3 |
| rosenbrock | – | 3.70e+07 (1.90e+07) | 0% | 7.32e-15 (4.59e-15) | 100% | 0.000 | 0.00 large | better | 1777 / 10880 | ×0.2 |
| schwefel_2_21 | – | 6.31e+01 (8.83e+00) | 0% | 5.14e-11 (6.21e-12) | 100% | 0.000 | 0.00 large | better | 2857 / 5227 | ×0.3 |
| schwefel_1_2 | – | 1.95e+02 (6.94e+01) | 0% | 8.39e-15 (3.20e-15) | 100% | 0.000 | 0.00 large | better | 2118 / 4290 | ×0.3 |
| schwefel_2_22 | – | 6.55e+01 (1.34e+01) | 0% | 5.47e-11 (8.94e-12) | 100% | 0.000 | 0.00 large | better | 2558 / 4064 | ×0.3 |
| ackley | – | 1.77e+01 (9.68e-01) | 0% | 3.03e-11 (4.73e-12) | 100% | 0.000 | 0.00 large | better | 2131 / 3758 | ×0.4 |
| levy | – | 1.01e+02 (3.40e+01) | 0% | 1.80e-14 (1.81e-14) | 100% | 0.000 | 0.00 large | better | 2530 / 3190 | ×0.4 |
| schaffer | – | 1.27e+01 (3.81e-01) | 0% | 1.02e+01 (1.47e+00) | 0% | 0.000 | 0.05 large | better | 2907 / 38328 | ×0.1 |
| griewank | – | 1.70e+02 (4.10e+01) | 0% | 4.35e-15 (1.63e-15) | 100% | 0.000 | 0.00 large | better | 1782 / 3337 | ×0.4 |
| rastrigin | – | 1.89e+02 (3.45e+01) | 0% | 4.88e+00 (2.68e+00) | 3% | 0.000 | 0.00 large | better | 570 / 3955 | ×0.3 |
| weierstrass | – | 2.42e+01 (2.62e+00) | 0% | 1.19e-10 (2.71e-11) | 100% | 0.000 | 0.00 large | better | 1786 / 4322 | ×0.5 |
| elliptic | – | 2.24e+08 (1.63e+08) | 0% | 2.60e-15 (1.06e-15) | 100% | 0.000 | 0.00 large | better | 2532 / 8206 | ×0.2 |
| different_powers | – | 7.91e+01 (3.26e+01) | 0% | 1.66e-12 (4.62e-13) | 100% | 0.000 | 0.00 large | better | 2832 / 12612 | ×0.2 |
| drop_wave | – | 1.00e+00 (4.88e-05) | 0% | 1.02e-01 (4.46e-02) | 0% | 0.000 | 0.00 large | better | 2859 / 9788 | ×0.2 |
| easom | – | 1.00e+00 (0) | 0% | 1.00e+00 (0) | 0% | 1.000 | 0.50 negligible | = | 1792 / 266 | ×0.5 |

## IPOP-CMA-ES — 100D, standard, 2,000,000 FEs

| Function | Diss. VOA mean | VOA mean (sd) | solved | VOA-GPU mean (sd) | solved | p (Holm) | A12 | verdict | replications VOA / VOA-GPU | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 0 | 0 (0) | 100% | 1.22e-15 (3.09e-16) | 100% | 1.000 | 0.50 negligible | = | 5053 / 5720 | ×0.4 |
| rosenbrock | 9.85e+01 | 9.86e+01 (4.87e-01) | 0% | 1.68e-03 (9.20e-03) | 97% | 0.000 | 0.00 large | better | 3559 / 61393 | ×0.1 |
| schwefel_2_26 | 2.37e+04 | 2.16e+04 (1.96e+03) | 0% | 7.31e+02 (2.55e+03) | 80% | 0.000 | 0.00 large | better | 1036 / 40620 | ×0.2 |
| schwefel_2_21 | 0 | 1.25e-246 (0) | 100% | 7.25e+00 (2.23e+01) | 70% | 0.030 | 0.65 medium | worse | 4235 / 62611 | ×0.1 |
| schwefel_1_2 | 0 | 0 (0) | 100% | 1.16e-13 (2.12e-14) | 100% | 1.000 | 0.50 negligible | = | 5746 / 19852 | ×0.2 |
| schwefel_2_22 | 0 | 0 (0) | 100% | 2.53e-10 (2.62e-11) | 100% | 1.000 | 0.50 negligible | = | 2517 / 20899 | ×0.2 |
| ackley | 3.41e-14 | 4.44e-16 (0) | 100% | 4.39e-11 (4.09e-12) | 100% | 1.000 | 0.50 negligible | = | 5073 / 7182 | ×0.3 |
| levy | 7.30e+01 | 8.62e+00 (4.55e-01) | 0% | 4.23e-14 (3.23e-14) | 100% | 0.000 | 0.00 large | better | 4221 / 6914 | ×0.3 |
| schaffer | 0 | 0 (0) | 100% | 4.67e+01 (6.05e-01) | 0% | 0.000 | 1.00 large | worse | 5114 / 113357 | ×0.0 |
| griewank | 2.46e-03 | 0 (0) | 100% | 1.57e-14 (5.19e-15) | 100% | 1.000 | 0.50 negligible | = | 4104 / 7476 | ×0.2 |
| rastrigin | 0 | 0 (0) | 100% | 2.01e+00 (6.52e+00) | 40% | 0.000 | 0.80 large | worse | 5086 / 7398 | ×0.3 |
| weierstrass | 0 | 0 (0) | 100% | 4.84e-02 (2.65e-01) | 97% | 1.000 | 0.52 negligible | = | 5086 / 8367 | ×0.5 |
| elliptic | 0 | 0 (0) | 100% | 3.03e-15 (2.69e-15) | 100% | 1.000 | 0.50 negligible | = | 2518 / 51951 | ×0.1 |
| different_powers | 0 | 0 (0) | 100% | 7.16e-11 (2.70e-11) | 100% | 1.000 | 0.50 negligible | = | 3561 / 73347 | ×0.1 |
| drop_wave | 9.47e-01 | 3.61e-02 (3.21e-02) | 43% | 5.04e-01 (1.67e-01) | 0% | 0.000 | 1.00 large | worse | 3563 / 55419 | ×0.0 |
| easom | 1.00e+00 | 1.00e+00 (0) | 0% | 1.00e+00 (0) | 0% | 1.000 | 0.50 negligible | = | 5736 / 496 | ×0.6 |

## IPOP-CMA-ES-GPU-cuda-float64 — 30D, standard, 1,000,000 FEs

| Function | Diss. VOA mean | VOA mean (sd) | solved | VOA-GPU mean (sd) | solved | p (Holm) | A12 | verdict | replications VOA / VOA-GPU | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 0 | 2.13e-15 (9.23e-16) | 100% | 2.31e-15 (8.58e-16) | 100% | 1.000 | 0.50 negligible | = | 2917 / 2963 | ×1.6 |
| rosenbrock | 2.87e+01 | 6.14e-15 (2.67e-15) | 100% | 7.23e-15 (3.05e-15) | 100% | 1.000 | 0.50 negligible | = | 10809 / 10568 | ×1.8 |
| schwefel_2_26 | 6.27e+03 | 3.21e-12 (9.17e-13) | 100% | 3.64e-12 (0) | 100% | 1.000 | 0.50 negligible | = | 4774 / 4476 | ×1.5 |
| schwefel_2_21 | 0 | 4.77e-11 (8.36e-12) | 100% | 4.84e-11 (7.15e-12) | 100% | 1.000 | 0.50 negligible | = | 6099 / 7297 | ×0.4 |
| schwefel_1_2 | 0 | 8.65e-15 (2.86e-15) | 100% | 9.44e-15 (4.49e-15) | 100% | 1.000 | 0.50 negligible | = | 4184 / 4052 | ×2.5 |
| schwefel_2_22 | 0 | 5.46e-11 (7.27e-12) | 100% | 5.45e-11 (6.36e-12) | 100% | 1.000 | 0.50 negligible | = | 3852 / 3908 | ×1.6 |
| ackley | 4.44e-16 | 3.18e-11 (3.21e-12) | 100% | 3.01e-11 (3.04e-12) | 100% | 1.000 | 0.50 negligible | = | 3527 / 3535 | ×2.9 |
| levy | 0 | 1.39e-14 (1.28e-14) | 100% | 1.37e-14 (1.31e-14) | 100% | 1.000 | 0.50 negligible | = | 3141 / 3142 | ×3.4 |
| schaffer | 0 | 9.37e+00 (1.80e+00) | 0% | 9.14e+00 (1.64e+00) | 0% | 1.000 | 0.48 negligible | = | 33765 / 30993 | ×1.0 |
| griewank | 0 | 4.60e-15 (2.58e-15) | 100% | 5.58e-15 (3.13e-15) | 100% | 1.000 | 0.50 negligible | = | 3065 / 3065 | ×3.3 |
| rastrigin | 0 | 1.41e-03 (4.76e-03) | 87% | 5.57e-05 (2.26e-04) | 93% | 1.000 | 0.46 negligible | = | 3675 / 3667 | ×2.3 |
| weierstrass | 0 | 1.45e-10 (6.30e-11) | 100% | 1.34e-10 (3.20e-11) | 100% | 1.000 | 0.50 negligible | = | 4363 / 4222 | ×6.3 |
| elliptic | 0 | 2.50e-15 (1.20e-15) | 100% | 2.87e-15 (1.73e-15) | 100% | 1.000 | 0.50 negligible | = | 8066 / 7923 | ×1.9 |
| different_powers | 0 | 1.74e-12 (6.62e-13) | 100% | 1.60e-12 (5.28e-13) | 100% | 1.000 | 0.50 negligible | = | 12368 / 12533 | ×1.6 |
| drop_wave | 1.06e-02 | 8.97e-02 (3.71e-02) | 0% | 1.14e-01 (5.55e-02) | 0% | 1.000 | 0.64 small | = | 10877 / 11454 | ×0.5 |
| easom | 1.00e+00 | 1.00e+00 (0) | 0% | 1.00e+00 (0) | 0% | 1.000 | 0.50 negligible | = | 266 / 266 | ×26.4 |

## IPOP-CMA-ES-GPU-cuda-float64 — 30D, shifted, 1,000,000 FEs

| Function | Diss. VOA mean | VOA mean (sd) | solved | VOA-GPU mean (sd) | solved | p (Holm) | A12 | verdict | replications VOA / VOA-GPU | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | – | 2.05e-15 (7.53e-16) | 100% | 2.24e-15 (6.23e-16) | 100% | 1.000 | 0.50 negligible | = | 3078 / 3062 | ×2.9 |
| rosenbrock | – | 7.32e-15 (4.59e-15) | 100% | 8.03e-15 (6.23e-15) | 100% | 1.000 | 0.50 negligible | = | 10880 / 10843 | ×1.6 |
| schwefel_2_21 | – | 5.14e-11 (6.21e-12) | 100% | 5.26e-11 (7.32e-12) | 100% | 1.000 | 0.50 negligible | = | 5227 / 5217 | ×2.1 |
| schwefel_1_2 | – | 8.39e-15 (3.20e-15) | 100% | 7.38e-15 (2.57e-15) | 100% | 1.000 | 0.50 negligible | = | 4290 / 4298 | ×2.5 |
| schwefel_2_22 | – | 5.47e-11 (8.94e-12) | 100% | 5.57e-11 (8.25e-12) | 100% | 1.000 | 0.50 negligible | = | 4064 / 4063 | ×2.8 |
| ackley | – | 3.03e-11 (4.73e-12) | 100% | 2.97e-11 (3.05e-12) | 100% | 1.000 | 0.50 negligible | = | 3758 / 3744 | ×3.0 |
| levy | – | 1.80e-14 (1.81e-14) | 100% | 1.41e-14 (1.38e-14) | 100% | 1.000 | 0.50 negligible | = | 3190 / 3150 | ×3.6 |
| schaffer | – | 1.02e+01 (1.47e+00) | 0% | 9.50e+00 (1.72e+00) | 0% | 1.000 | 0.39 small | = | 38328 / 36420 | ×1.0 |
| griewank | – | 4.35e-15 (1.63e-15) | 100% | 6.75e-15 (4.91e-15) | 100% | 1.000 | 0.50 negligible | = | 3337 / 3313 | ×3.3 |
| rastrigin | – | 4.88e+00 (2.68e+00) | 3% | 4.84e+00 (2.36e+00) | 0% | 1.000 | 0.52 negligible | = | 3955 / 4155 | ×1.6 |
| weierstrass | – | 1.19e-10 (2.71e-11) | 100% | 1.27e-10 (3.42e-11) | 100% | 1.000 | 0.50 negligible | = | 4322 / 4293 | ×12.3 |
| elliptic | – | 2.60e-15 (1.06e-15) | 100% | 2.21e-15 (9.40e-16) | 100% | 1.000 | 0.50 negligible | = | 8206 / 8221 | ×1.8 |
| different_powers | – | 1.66e-12 (4.62e-13) | 100% | 1.57e-12 (5.66e-13) | 100% | 1.000 | 0.50 negligible | = | 12612 / 12572 | ×1.7 |
| drop_wave | – | 1.02e-01 (4.46e-02) | 0% | 1.09e-01 (4.10e-02) | 0% | 1.000 | 0.57 small | = | 9788 / 9767 | ×1.6 |
| easom | – | 1.00e+00 (0) | 0% | 1.00e+00 (0) | 0% | 1.000 | 0.50 negligible | = | 266 / 266 | ×26.6 |

## IPOP-CMA-ES-GPU-cuda-float64 — 100D, standard, 2,000,000 FEs

| Function | Diss. VOA mean | VOA mean (sd) | solved | VOA-GPU mean (sd) | solved | p (Holm) | A12 | verdict | replications VOA / VOA-GPU | speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 0 | 1.22e-15 (3.09e-16) | 100% | 1.10e-15 (2.28e-16) | 100% | 1.000 | 0.50 negligible | = | 5720 / 5722 | ×12.3 |
| rosenbrock | 9.85e+01 | 1.68e-03 (9.20e-03) | 97% | 2.69e-14 (6.89e-15) | 100% | 1.000 | 0.48 negligible | = | 61393 / 61042 | ×6.5 |
| schwefel_2_26 | 2.37e+04 | 7.31e+02 (2.55e+03) | 80% | 6.71e+01 (1.38e+02) | 67% | 1.000 | 0.55 negligible | = | 40620 / 35533 | ×4.9 |
| schwefel_2_21 | 0 | 7.25e+00 (2.23e+01) | 70% | 5.78e+00 (2.20e+01) | 83% | 1.000 | 0.43 small | = | 62611 / 48167 | ×3.8 |
| schwefel_1_2 | 0 | 1.16e-13 (2.12e-14) | 100% | 1.21e-13 (1.96e-14) | 100% | 1.000 | 0.50 negligible | = | 19852 / 20132 | ×7.6 |
| schwefel_2_22 | 0 | 2.53e-10 (2.62e-11) | 100% | 2.56e-10 (5.21e-11) | 100% | 1.000 | 0.50 negligible | = | 20899 / 15286 | ×4.2 |
| ackley | 3.41e-14 | 4.39e-11 (4.09e-12) | 100% | 4.43e-11 (3.24e-12) | 100% | 1.000 | 0.50 negligible | = | 7182 / 7030 | ×11.4 |
| levy | 7.30e+01 | 4.23e-14 (3.23e-14) | 100% | 2.94e-14 (1.90e-14) | 100% | 1.000 | 0.50 negligible | = | 6914 / 7058 | ×11.4 |
| schaffer | 0 | 4.67e+01 (6.05e-01) | 0% | 4.64e+01 (9.36e-01) | 0% | 1.000 | 0.44 small | = | 113357 / 112353 | ×6.3 |
| griewank | 2.46e-03 | 1.57e-14 (5.19e-15) | 100% | 1.82e-14 (7.37e-15) | 100% | 1.000 | 0.50 negligible | = | 7476 / 7463 | ×11.4 |
| rastrigin | 0 | 2.01e+00 (6.52e+00) | 40% | 8.99e-01 (2.40e+00) | 30% | 1.000 | 0.47 negligible | = | 7398 / 7363 | ×10.7 |
| weierstrass | 0 | 4.84e-02 (2.65e-01) | 97% | 8.90e-10 (1.50e-10) | 100% | 1.000 | 0.48 negligible | = | 8367 / 8210 | ×40.3 |
| elliptic | 0 | 3.03e-15 (2.69e-15) | 100% | 2.32e-15 (6.88e-16) | 100% | 1.000 | 0.50 negligible | = | 51951 / 52015 | ×6.7 |
| different_powers | 0 | 7.16e-11 (2.70e-11) | 100% | 7.37e-11 (2.20e-11) | 100% | 1.000 | 0.50 negligible | = | 73347 / 73195 | ×6.5 |
| drop_wave | 9.47e-01 | 5.04e-01 (1.67e-01) | 0% | 4.58e-01 (7.12e-02) | 0% | 1.000 | 0.46 negligible | = | 55419 / 50010 | ×5.7 |
| easom | 1.00e+00 | 1.00e+00 (0) | 0% | 1.00e+00 (0) | 0% | 1.000 | 0.50 negligible | = | 496 / 496 | ×71.8 |
