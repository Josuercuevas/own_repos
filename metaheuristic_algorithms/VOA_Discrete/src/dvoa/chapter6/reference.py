"""Values transcribed from the dissertation (Dissertation_v1.1, Chapter 6, pp. 64-66).

``REPORTED[method][problem]`` = five ``(average, max, min)`` triples, Instances 1-5, over 50
runs (Sec. 6.3). Tables 6.1-6.5 are in the order smallest position value, transformation
function, Newton method, swap mutation, 1-opt/2-opt. Table 6.5 is captioned "Smallest
position value" in the dissertation but its header reads "1-opt (for strong) and 2-opt (for
common)"; the header is used here.

The dissertation does not name the instances ("Instance 1" ... "Instance 5"). ``CANDIDATES``
records, for each column, the library instance whose known optimum the reported numbers point
to, with a confidence level and the reason. These are inferences, not facts: replace them as
soon as the original instance list is found.

Transcribed by hand from rendered PDF pages; double-check against the original before quoting.
"""
from typing import Dict, List, Tuple

METHODS = ("spv", "tf", "newton", "swap", "opt")
PROBLEMS = ("tsp", "cvrp", "qap", "gap", "top")
RUNS = 50
TABLE = {"spv": "6.1", "tf": "6.2", "newton": "6.3", "swap": "6.4", "opt": "6.5"}

_T = Tuple[float, float, float]
REPORTED: Dict[str, Dict[str, List[_T]]] = {
    "spv": {  # Table 6.1
        "tsp": [(118282.00, 118282.00, 118282.00), (11464.25, 12698.41, 11239.18), (8107.40, 8874.19, 7597.85),
                (589.36, 601.87, 553.57), (2725.75, 2866.39, 2658.27)],
        "cvrp": [(787.79, 799.08, 784.04), (951.93, 954.62, 950.75), (1054.76, 1088.58, 1032.79),
                 (1083.77, 1111.06, 1082.10), (1232.17, 1826.71, 1213.67)],
        "qap": [(1696.17, 1699.58, 1694.47), (3895.23, 3908.54, 3876.50), (7293.92, 7341.26, 7104.33),
                (93560.82, 96886.08, 91733.04), (90561.03, 92833.61, 89812.30)],
        "gap": [(392.37, 399.23, 344.40), (674.30, 711.60, 671.78), (600.63, 629.17, 568.61),
                (1248.30, 1335.04, 1170.71), (1599.66, 1715.79, 1504.78)],
        "top": [(15.00, 15.00, 15.00), (90.00, 90.00, 90.00), (218.13, 226.26, 208.16),
                (469.43, 494.53, 435.47), (802.63, 844.36, 747.60)],
    },
    "tf": {  # Table 6.2
        "tsp": [(118282.00, 118282.00, 118282.00), (10740.50, 10855.70, 10698.06), (7549.07, 7855.71, 7488.34),
                (547.74, 572.73, 541.96), (2622.15, 3019.54, 2517.77)],
        "cvrp": [(784.00, 784.00, 784.00), (918.65, 922.46, 916.53), (1028.73, 1029.43, 1024.86),
                 (1048.37, 1053.29, 1041.92), (1195.47, 1200.67, 1186.91)],
        "qap": [(1652.00, 1652.00, 1652.00), (3803.03, 3813.01, 3802.67), (7093.88, 7094.24, 7087.91),
                (93862.43, 93866.65, 93859.35), (91405.41, 91410.62, 91398.42)],
        "gap": [(336.00, 336.00, 336.00), (659.20, 667.99, 659.00), (579.08, 579.72, 578.74),
                (1159.25, 1161.65, 1153.77), (1490.60, 1494.35, 1484.10)],
        "top": [(15.00, 15.00, 15.00), (90.40, 93.06, 90.00), (209.68, 211.47, 207.45),
                (418.09, 421.46, 414.17), (719.24, 727.91, 710.67)],
    },
    "newton": {  # Table 6.3
        "tsp": [(118282.00, 118282.00, 118282.00), (11365.24, 12465.30, 10869.96), (7823.33, 8594.26, 7565.36),
                (566.32, 579.12, 539.65), (2656.96, 2763.21, 2593.45)],
        "cvrp": [(784.25, 785.45, 784.00), (915.26, 917.41, 914.12), (1016.54, 1084.56, 1009.56),
                 (1096.36, 1105.25, 1063.89), (1201.36, 1765.42, 1561.00)],
        "qap": [(1652.36, 1652.00, 1652.00), (3756.15, 3763.15, 3721.45), (6993.36, 7105.12, 6934.12),
                (92554.12, 92845.96, 91425.85), (90412.59, 90712.52, 89045.75)],
        "gap": [(385.12, 389.54, 336.00), (695.42, 705.45, 657.12), (615.85, 626.52, 564.15),
                (1245.23, 1285.56, 1135.42), (1645.85, 1698.87, 1452.12)],
        "top": [(15.00, 15.00, 15.00), (90.00, 90.00, 90.00), (216.45, 218.85, 206.45),
                (466.45, 489.91, 415.85), (784.52, 812.31, 712.85)],
    },
    "swap": {  # Table 6.4
        "tsp": [(118282.00, 118282.00, 118282.00), (10775.79, 10781.34, 10772.32), (7647.09, 7651.07, 7638.56),
                (551.99, 555.46, 546.77), (2658.65, 2687.49, 2635.39)],
        "cvrp": [(784.00, 784.00, 784.00), (925.16, 929.18, 923.18), (1022.83, 1032.21, 1020.93),
                 (1057.34, 1063.84, 1047.41), (1208.34, 1285.62, 1182.16)],
        "qap": [(1652.00, 1652.00, 1652.00), (3806.63, 3814.63, 3799.76), (7098.62, 7100.09, 7098.01),
                (93870.65, 94675.50, 91663.61), (91810.49, 92512.28, 90503.44)],
        "gap": [(336.00, 336.00, 336.00), (660.18, 662.18, 657.62), (573.29, 579.08, 568.44),
                (1166.87, 1168.06, 1162.14), (1502.69, 1565.23, 1459.95)],
        "top": [(15.00, 15.00, 15.00), (90.55, 92.50, 90.00), (211.78, 213.07, 206.00),
                (421.67, 431.07, 410.25), (725.76, 731.46, 719.47)],
    },
    "opt": {  # Table 6.5
        "tsp": [(118282.00, 118282.00, 118282.00), (10768.99, 10778.02, 10700.04), (7638.47, 7646.85, 7628.83),
                (551.29, 553.70, 546.10), (2653.73, 2686.70, 2627.71)],
        "cvrp": [(784.00, 784.00, 784.00), (915.56, 928.42, 928.42), (1015.23, 1022.50, 1022.50),
                 (1056.63, 1063.83, 1046.07), (1207.00, 1283.21, 1172.87)],
        "qap": [(1652.00, 1652.00, 1652.00), (3752.56, 3808.34, 3725.26), (7016.02, 7037.10, 7005.86),
                (92869.69, 93675.47, 91662.80), (90703.26, 91009.99, 90493.46)],
        "gap": [(336.00, 336.00, 336.00), (659.59, 667.60, 657.93), (568.36, 576.75, 567.16),
                (1166.35, 1166.95, 1161.05), (1493.75, 1560.08, 1451.15)],
        "top": [(15.00, 15.00, 15.00), (90.00, 90.00, 90.00), (207.23, 209.87, 206.11),
                (415.35, 419.80, 411.56), (715.86, 719.55, 710.19)],
    },
}

# (instance key or None, confidence, reason). Confidence: high / medium / low / none.
CANDIDATES: Dict[str, List[Tuple]] = {
    "tsp": [
        ("bier127", "medium", "every method reports exactly 118282.00, the TSPLIB optimum of bier127"),
        ("att48", "medium", "values 10698-12698 sit just above the att48 optimum 10628 (ATT distance)"),
        ("berlin52", "low", "values near the berlin52 optimum 7542, but the reported minimum 7488.34 (Table 6.2) is below it"),
        ("eil76", "medium", "values 539.65-601.87 sit just above the eil76 optimum 538"),
        ("a280", "low", "values near the a280 optimum 2579, but the reported minimum 2517.77 (Table 6.2) is below it"),
    ],
    "cvrp": [
        ("A-n32-k5", "high", "four methods report exactly 784.00, the optimum of A-n32-k5"),
        ("A-n46-k7", "medium", "values 914.12-954.62 sit just above the A-n46-k7 optimum 914"),
        ("A-n53-k7", "medium", "values near the A-n53-k7 optimum 1010 (reported min 1009.56)"),
        ("A-n61-k9", "low", "values 1041.92-1111.06; A-n61-k9 (best known 1034-1035) is one of several possibilities"),
        ("A-n65-k9", "low", "values 1172.87-1826.71; A-n65-k9 (best known 1174-1177) is one of several possibilities"),
    ],
    "qap": [
        ("had12", "high", "four methods report exactly 1652.00, the optimum of had12"),
        ("had16", "medium", "values 3721.45-3908.54 sit just above the had16 optimum 3720"),
        ("had20", "medium", "values 6934.12-7341.26 sit above the had20 optimum 6922"),
        ("kra30b", "low", "every reported minimum (>= 91425.85) is above the kra30b optimum 91420"),
        ("kra30a", "low", "every reported minimum (>= 89045.75) is above the kra30a optimum 88900 (kra32, 88700, also fits)"),
    ],
    "gap": [
        ("c515-1", "high", "four methods report exactly 336.00, the optimum of c515-1 (gap1, problem 1)"),
        ("c530-1", "medium", "values 657-711 sit just above the c530-1 optimum 656 (gap4, problem 1)"),
        ("c525-2", "low", "values 564-629 near 563-564 fit c525-2, c525-5, c824-1 and c824-3 equally"),
        ("c848-1", "low", "values 1135-1335 near 1133-1141 fit several c848 problems (gap8)"),
        ("c1060-1", "medium", "values 1451-1716 sit just above the c1060-1 optimum 1451 (gap12, problem 1)"),
    ],
    "top": [(None, "none", "TOP instances could not be identified from the reported values")] * 5,
}


def candidate(problem: str, index: int):
    """Instance key for ``problem`` column ``index`` (0-based), or None."""
    return CANDIDATES[problem][index][0]
