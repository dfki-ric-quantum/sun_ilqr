"""Run IDs of the paper. The settings of each run are stored in its folder
results/<model>/<qubits>/<gate>/<model>/<BO config>/<method>/<run ID>/ (*_validation.json),
one folder per gate. Methods: lie = Lie iLQR, inv = Euclidean iLQR with the phase-invariant cost, euc = Euclidean iLQR,
geope = GEOPE, grape = L-BFGS GRAPE (runs of the GEOPE code, not reproduced here).
T = N - 1 time steps.
"""

# Sec. IV B (T = 12), Sec. IV B 2 and App. J (minimal T), App. I (inv vs euc); no BO for iLQR
RUNS_2LOCAL = {
    "3q T=12": {
        "lie": 97277,
        "inv": 97289,
        "euc": 97283,
        "geope": 97304,
        "grape": 97313,
    },
    "3q T=2": {
        "lie": 97278,
        "inv": 97290,
        "euc": 97284,
        "geope": 97307,
        "grape": 97316,
    },
    "4q T=12": {
        "lie": 97279,
        "inv": 97291,
        "euc": 97285,
        "geope": 97305,
        "grape": 97314,
    },
    "4q T=4": {
        "lie": 97280,
        "inv": 97292,
        "euc": 97286,
        "geope": 97308,
        "grape": 97317,
    },
    "5q T=12": {
        "lie": 97282,
        "inv": 97294,
        "euc": 97288,
        "geope": 97306,
        "grape": 97315,
    },
    "5q T=10": {
        "lie": 97281,
        "inv": 97293,
        "euc": 97287,
        "geope": 97309,
        "grape": 97318,
    },
}

# Sec. IV C, App. I; no BO for iLQR
RUNS_RYD = {
    "3q T=12": {
        "lie": 97295,
        "inv": 97298,
        "euc": 97301,
        "geope": 97310,
        "grape": 97319,
    },
    "4q T=40": {
        "lie": 97296,
        "inv": 97299,
        "euc": 97302,
        "geope": 97311,
        "grape": 97320,
    },
    "5q T=120": {
        "lie": 97297,
        "inv": 97300,
        "euc": 97303,
        "geope": 97312,
        "grape": 97321,
    },
}

# Sec. IV D, App. K; smoothed controls, BO of the weights, one seed
RUNS_IBM = {
    "1q2l": {"lie": 9767001, "inv": 9767005, "euc": 9767009},
    "1q3l": {"lie": 9767013, "inv": 9767016, "euc": 9767021},
    "2q2l": {"lie": 9767025, "inv": 976074, "euc": 9767028},
    "2q3l": {"lie": 975781, "inv": 976083, "euc": 975754},
}

# all four settings of the BO per example and method (RUNS_IBM shows one of them), in the order
# glibc_old, zero_old, glibc_new, zero_new: start from the C++ (glibc) amplitudes or zero,
# old regularization (alpha schedule, state regularization) or new (Levenberg-Marquardt rho, nielsen schedule)
IBM_SETTINGS = ("glibc_old", "zero_old", "glibc_new", "zero_new")
RUNS_IBM_SETTINGS = {
    "1q2l": {
        "lie": (9767000, 9767001, 9767002, 9767003),
        "inv": (9767004, 9767005, 9767006, 9767007),
        "euc": (9767008, 9767009, 9767010, 9767011),
    },
    "1q3l": {
        "lie": (9767012, 9767013, 9767014, 9767015),
        "inv": (9767016, 9767017, 9767018, 9767019),
        "euc": (9767020, 9767021, 9767022, 9767023),
    },
    "2q2l": {
        "lie": (9767024, 9767025, 9767026, 9767027),
        "inv": (976071, 976072, 976073, 976074),
        "euc": (9767028, 9767029, 9767030, 9767031),
    },
    "2q3l": {
        "lie": (975781, 975782, 975783, 975784),
        "inv": (976081, 976082, 976083, 976084),
        "euc": (975751, 975752, 975753, 975754),
    },
}
