"""Runs of the smoothed-control results with the best hyperparameters of the paper.
    python reproduction/reprod_smoothed_best.py [n] [examples ...]
"""
import subprocess
import sys

sys.path.insert(0, ".")
from reproduction.paper_runs import RUNS_IBM

args = sys.argv[1:]
n = int(args.pop(0)) if args and args[0].isdigit() else 1
GATE = {"1q2l": "ix_conj", "1q3l": "ixl3_conj", "2q2l": "xz_conj", "2q3l": "xzl3_conj"}
BO = {"1q2l": "bo_2params_irr2_100_ns1", "1q3l": "bo_2params_irr2_100_ns1", "2q2l": "bo_2params_irr2_100_ns1",
      "2q3l": "bo_2params_irr0_100_ns1"}  # the BO config only sets the seed and the result folder here
for q, methods in RUNS_IBM.items():
    if args and q not in args:
        continue
    for method, run_id in methods.items():
        cmd = [sys.executable, "main.py", "-b", BO[q], "-c", f"{GATE[q]}_ibm_{method}", "-p", "configs.ibm.best.",
               "--skip-bo", "-r", str(10 * run_id + n)]
        print(" ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)
