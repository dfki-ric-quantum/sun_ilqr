"""Quick test: code change vs. saved reference, bit-identical.
Solves seed 16 of the runs in QUICK in memory.
Run in the docker image (the paper pickles need pandas 3).

    python reproduction/quick_test.py save     # store the reference
    python reproduction/quick_test.py          # compare with the reference
"""

import glob
import os
import sys
import time

sys.path.insert(0, ".")
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from reproduction.regression import stored
from src.settings import run_config
from src.utils.utils_main import prepare_configfile, run_seed

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quick_test_reference.npz")
SEED = 16
# (run ID, gate): Euc Inv 2-local minimal T, Lie 2-local T = 12, Euc and Lie (drift) Rydberg,
# smoothed IBM Lie 1q3l, Euc 1q3l, Euc Inv 2q2l, Euc Inv 1q3l with glibc start and old regularization
QUICK = [
    (97290, "fredkin"),
    (97277, "ccz"),
    (97302, "w3px"),
    (97296, "w3pz"),
    (9767013, "ixl3_conj"),
    (9767021, "ixl3_conj"),
    (976074, "xz_conj"),
    (9767016, "ixl3_conj"),
]
GREEN, ORANGE, RED, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[0m"


def run_folders(run_id):
    """Folders of one run ID, one per gate (results/<model>/<qubits>/<gate>/.../<run ID>/)."""
    return sorted(glob.glob(f"results/*/*/*/*/*/*/{run_id}/"))


def rerun(folder, seeds):
    """Reruns the seeds with the config stored in the folder: {seed: (iterations, curve, controls)}."""
    bo_name = folder.split("/")[5]
    config, hilbertspace = prepare_configfile(
        run_config(folder, None, None, None), bo_name, "999995"
    )
    config.SOLVER["verbose"] = 0
    out = {}
    for seed in seeds:
        count, traj, infids, *_ = run_seed(config, hilbertspace, seed)
        n = int(count)
        out[seed] = (n, np.asarray(infids)[: n + 1], np.asarray(traj.u_traj))
    return out


def quick(mode):
    ref = dict(np.load(REF)) if os.path.exists(REF) else {}
    if mode == "check" and not ref:
        sys.exit(f"no reference {REF}; run 'save' first (before changing code)")
    all_ok = True
    for run_id, gate in QUICK:
        folder = next(f for f in run_folders(run_id) if f.split("/")[3] == gate)
        t0 = time.perf_counter()
        n, inf, u = rerun(folder, [SEED])[SEED]
        key = f"{run_id}_{gate}"
        n_paper = stored(folder, SEED)[0]
        line = f"{key:18s} {n:3d} it (paper {n_paper:3d}), {time.perf_counter() - t0:5.1f} s  "
        if mode == "save":
            ref[key + "_inf"], ref[key + "_u"] = inf, u
            print(line + "saved", flush=True)
        else:
            ok = np.array_equal(inf, ref[key + "_inf"]) and np.array_equal(
                u, ref[key + "_u"]
            )
            all_ok &= ok
            ok_color = GREEN if n == n_paper else ORANGE
            print(line + (ok_color + "OK" if ok else RED + "CHANGED") + RESET, flush=True)
    if mode == "save":
        np.savez(REF, **ref)
        print("reference:", REF)
    return all_ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode not in ("save", "check"):
        sys.exit(__doc__)
    ok = quick(mode)
    if mode != "save":
        print(GREEN + "okay" + RESET if ok else RED + "NOT okay" + RESET)
        sys.exit(0 if ok else 1)
