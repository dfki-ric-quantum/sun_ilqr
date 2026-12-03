import os

import pandas as pd

def load_data(directory):
    dicts = []
    print("Loaded files from ", directory)
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        if ".pkl" in file_path:
            pd_dict = pd.read_pickle(file_path)
            dicts.append(pd_dict)
    return dicts


def store_data(data_dict, data_name, save_dict, seed, verbose=1):
    os.makedirs(save_dict["path"], exist_ok=True)
    path = (
        save_dict["path"]
        + save_dict["run_name"]
        + "_"
        + data_name
        + "_"
        + str(seed)
        + ".pkl"
    )

    pd_dict = {}
    pd_dict["label"] = save_dict["run_name"]
    pd_dict["data"] = data_dict
    df = pd.DataFrame(pd_dict)
    df.to_pickle(path)
    if verbose > 0:
        print("Data stored to:", path)


def environment_info() -> dict:
    """Machine and software of this run stored next to the per-seed results."""
    import datetime
    import platform
    import socket
    import subprocess
    import sys

    import jax
    import jaxlib

    def first(path, key):
        try:
            with open(path) as f:
                for line in f:
                    if line.startswith(key):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return None

    def git(*args):
        try:
            out = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=os.path.dirname(os.path.abspath(__file__)),
            )
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "time_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "hostname": socket.gethostname(),
        "cpu_model": first("/proc/cpuinfo", "model name") or platform.processor(),
        "cpus_available": len(os.sched_getaffinity(0)),
        "cpus_node": os.cpu_count(),
        "mem_total": first("/proc/meminfo", "MemTotal"),
        "slurm": {
            k: os.environ.get(k)
            for k in (
                "SLURM_JOB_ID",
                "SLURM_JOB_NODELIST",
                "SLURM_CPUS_PER_TASK",
                "SLURM_MEM_PER_NODE",
                "SLURM_JOB_PARTITION",
            )
        },
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_devices": [str(d) for d in jax.devices()],
        # without git (e.g. in the container) from the job: export GIT_COMMIT
        "git_commit": git("rev-parse", "HEAD") or os.environ.get("GIT_COMMIT"),
        "git_dirty": None if status is None else bool(status),
    }


def write_validation(path, run_name, environment, timing, config=None):
    """<path><run_name>_validation.json next to the per-seed pickles:
    the machine and software of the validation runs,
    their timing totals and the final settings."""
    import json

    os.makedirs(path, exist_ok=True)
    with open(path + run_name + "_validation.json", "w") as f:
        json.dump(
            {"environment": environment, "timing": timing, "config": config},
            f,
            indent=2,
        )
