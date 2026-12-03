"""Tables and plots of the 2-local and Rydberg results (run IDs in reproduction/paper_runs.py).
Per configuration: data.py (table and stats of all methods, and of Euc Inv vs Euc for App. I)
and plots.py (aggregated and, with --gate-plots, per-gate plots).
Outputs in results/<model>/<q>2l/aggregated/ and the per-gate run folders.

    python postprocessing/postprocess.py [n] [filter ...] [--gate-plots]

n = 0 (default): the paper runs with GEOPE and GRAPE (read from results/geope/);
n >= 1: the runs of reproduction/reproduce.py with the same n (run ID 10 * <paper run ID> + n), Lie, Euc Inv, Euc only.
Filters select configurations by a substring of "<model> <name>", e.g. "2local 3q" or "T=12".
"""

import os
import subprocess
import sys

sys.path.insert(0, ".")  # repo root (run from there)
from reproduction.paper_runs import RUNS_2LOCAL, RUNS_RYD
from reproduction.reproduce import new_run_id

BO_ILQR, BO_GEOPE = "bo_none_ns25", "bo_1param_logsumthr_ns25_log"
METHODS = {
    "lie": "g",
    "inv": "iso",
    "euc": "iso",
    "geope": "geope",
    "grape": "grape-lbfgs",
}
GATES = {"3q": "ccz fredkin toffoli w2px w2pz", "4q": "w3px w3pz", "5q": "w4px w4pz"}
# iteration axis cut of the aggregated and the per-gate plots
CUTS = {
    "3q T=2": (60, 200),
    "4q T=4": (75, 75),
    "5q T=10": (75, 75),
}  # otherwise (25, 25)


def run(log, script, methods, ids, gates, model, *extra):
    bos = [BO_GEOPE if m in ("geope", "grape") else BO_ILQR for m in methods]
    cmd = [
        sys.executable,
        script,
        "-g",
        *gates,
        "--model",
        model,
        "-m",
        *[METHODS[m] for m in methods],
        "-r",
        *map(str, ids),
        "-b",
        *bos,
        *extra,
    ]
    print(" ".join(cmd[1:]), flush=True)
    log.write(" ".join(cmd[1:]) + "\n")
    log.flush()
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    flags = [a for a in sys.argv[1:] if a == "--gate-plots"]
    args = [a for a in sys.argv[1:] if a not in flags]
    n = int(args.pop(0)) if args and args[0].isdigit() else 0
    for model, runs in (("2local", RUNS_2LOCAL), ("ryd", RUNS_RYD)):
        for name, ids in runs.items():
            if args and not any(f in f"{model} {name}" for f in args):
                continue
            methods = (
                ["lie", "inv", "geope", "grape"] if n == 0 else ["lie", "inv", "euc"]
            )
            run_ids = [ids[m] if n == 0 else new_run_id(ids[m], n) for m in methods]
            gates = GATES[name.split()[0]].split()
            cut_agg, cut_runs = CUTS.get(name, (25, 25))
            tag = "_".join(f"{METHODS[m]}{i}" for m, i in zip(methods, run_ids))
            folder = f"results/{model}/{name.split()[0]}2l/aggregated/logs/"
            os.makedirs(folder, exist_ok=True)
            with open(f"{folder}{tag}.log", "w") as log:
                run(log, "postprocessing/data.py", methods, run_ids, gates, model)
                if n == 0:  # App. I: Euc Inv vs Euc (Euc Inv is the reference)
                    run(
                        log,
                        "postprocessing/data.py",
                        ["inv", "euc"],
                        [ids["inv"], ids["euc"]],
                        gates,
                        model,
                    )
                # plots.py recomputes the final infidelity from the stored controls as a check, not for 5q (slow)
                check = ["--no-check-controls"] if name.startswith("5q") else []
                run(
                    log,
                    "postprocessing/plots.py",
                    methods,
                    run_ids,
                    gates,
                    model,
                    "--cut-mean",
                    str(cut_agg),
                    "--cut-runs",
                    str(cut_runs),
                    *check,
                    *flags,
                )
            print(f"log: {folder}{tag}.log", flush=True)
