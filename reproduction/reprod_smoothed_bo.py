"""BO reproduction of the smoothed-control runs.
    python reproduction/reprod_smoothed_bo.py [n] [examples ...]
"""
import subprocess
import sys

sys.path.insert(0, ".")
from reproduction.paper_runs import IBM_SETTINGS, RUNS_IBM_SETTINGS

args = sys.argv[1:]
n = int(args.pop(0)) if args and args[0].isdigit() else 1
GATE = {"1q2l": "ix_conj", "1q3l": "ixl3_conj", "2q2l": "xz_conj", "2q3l": "xzl3_conj"}
BO = {"1q2l": "bo_2params_irr2_100_ns1", "1q3l": "bo_2params_irr2_100_ns1", "2q2l": "bo_2params_irr2_100_ns1",
      "2q3l": "bo_2params_irr0_100_ns1"}  # 2q3l: rotation weight 0
for q, methods in RUNS_IBM_SETTINGS.items():
    if args and q not in args:
        continue
    for method, ids in methods.items():
        folder = "g" if method == "lie" else "iso"
        for setting, run_id in zip(IBM_SETTINGS, ids):
            cmd = [sys.executable, "main.py", "-b", BO[q], "-c", f"{GATE[q]}_ibm_{folder}_d_{setting}",
                   "-p", f"configs.ibm.{folder}.", "-r", str(10 * run_id + n)]
            if method == "inv":
                cmd += ["--cost-name", "quadratic_phase_inv_d"]
            print(" ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, check=True)
