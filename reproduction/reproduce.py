"""Reproduces the 2-local and Rydberg iLQR runs of the paper:
one main.py run per paper run and gate, with the config stored in the paper run folder (--from) and without BO (--skip-bo).

    python reproduction/reproduce.py [n] [filter ...] [--with-5q]

n: number of the reproduction (1-9, default 1). Filters select run folders by a substring,
e.g. 2local, 3q2l or 97278. 5q only with --with-5q (hours).
"""

import glob
import subprocess
import sys

sys.path.insert(0, ".")  # repo root (run from there)
from reproduction.paper_runs import RUNS_2LOCAL, RUNS_RYD


def paper_folders(with_5q=False, filters=(), sections=(RUNS_2LOCAL, RUNS_RYD)):
    """(paper run ID, run folder) of the paper runs, one folder per gate."""
    out = []
    for runs in sections:
        for methods in runs.values():
            for method, run_id in methods.items():
                if method in ("geope", "grape"):
                    continue
                for folder in sorted(glob.glob(f"results/*/*/*/*/*/*/{run_id}/")):
                    if filters and not any(f in folder for f in filters):
                        continue
                    if folder.split("/")[2].startswith("5q") and not with_5q:
                        continue
                    out.append((run_id, folder))
    return out


def new_run_id(run_id, n):
    return 10 * run_id + n


if __name__ == "__main__":
    args = sys.argv[1:]
    n = int(args.pop(0)) if args and args[0].isdigit() else 1
    with_5q = "--with-5q" in args
    filters = [a for a in args if not a.startswith("--")]
    for run_id, folder in paper_folders(with_5q, filters):
        bo_name = folder.split("/")[5]
        cmd = [
            sys.executable,
            "main.py",
            "-b",
            bo_name,
            "--from",
            folder,
            "--skip-bo",
            "-r",
            str(new_run_id(run_id, n)),
        ]
        print(" ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
