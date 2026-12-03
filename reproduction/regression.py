"""Compares the iterations per seed of the runs made by reproduction/reproduce.py
(run ID 10 * <paper run ID> + n, default n = 1) with the paper runs.
Run in the docker image (the paper pickles need pandas 3).

    python reproduction/regression.py [n] [filter ...] [--with-5q]

Other CPUs than the paper's (AMD EPYC, AVX-512) can change single seeds by a few iterations.
Filters select run folders by a substring, e.g. 2local, 3q2l or 97278.
"""

import glob
import json
import os
import pickle
import sys

sys.path.insert(0, ".")
import numpy as np

from reproduction.reproduce import new_run_id, paper_folders

GREEN, ORANGE, RED, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[0m"


def stored(folder, seed):
    """(iterations, infidelity curve) of one seed of a stored run."""
    f = glob.glob(os.path.join(folder, f"*_time_controls_{seed}.pkl"))[0]
    data = list(pickle.load(open(f, "rb"))["data"])
    curve = next(d for d in data if "infids" in d)
    n = int(curve["count"])
    return n, np.asarray(curve["infids"])[: n + 1]


def stored_seeds(folder):
    files = glob.glob(os.path.join(folder, "*_time_controls_*.pkl"))
    return sorted(int(f.rsplit("_", 1)[1][:-4]) for f in files)


def break_infid(folder):
    """Target infidelity of a stored run (its config in *_validation.json)."""
    f = glob.glob(os.path.join(folder, "*_validation.json"))[0]
    return json.load(open(f))["config"]["SOLVER"]["break_infid"]


def compare(args):
    n = int(args.pop(0)) if args and args[0].isdigit() else 1
    filters = [a for a in args if not a.startswith("--")]
    for run_id, folder in paper_folders("--with-5q" in args, filters):
        new_folder = folder.replace(f"/{run_id}/", f"/{new_run_id(run_id, n)}/")
        seeds = stored_seeds(folder)
        target = break_infid(folder)
        new = {s: stored(new_folder, s) for s in stored_seeds(new_folder)}
        paper = {s: stored(folder, s) for s in seeds}
        diff = [s for s in seeds if s not in new or new[s][0] != paper[s][0]]
        red = [
            s
            for s in diff
            if s not in new or (new[s][1][-1] <= target) != (paper[s][1][-1] <= target)
        ]
        color = RED + "DIFF" if red else (ORANGE + "DIFF" if diff else GREEN + "OK")
        print(
            f"{new_folder:60s} equal iterations {len(seeds) - len(diff):2d}/{len(seeds)}  "
            + color
            + RESET,
            flush=True,
        )
        for s in diff:
            print(
                (RED if s in red else "")
                + f"    seed {s}: {new[s][0] if s in new else 'missing'} it, paper {paper[s][0]}"
                + RESET,
                flush=True,
            )


if __name__ == "__main__":
    compare(sys.argv[1:])
