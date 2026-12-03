"""Infidelity plots of the 2-local and Rydberg results.
Called by postprocessing/postprocess.py.
Over all gates the geometric mean (infids_iterations_*.pdf in results/<model>/<q>/aggregated/<run IDs>/) with a legend,
with --gate-plots per gate all runs (infids_runs_*.pdf in the gate folder), each with a legend.
Prints per gate and method the mean iterations and the BO objective,
and checks the final infidelity against the one recomputed from the stored controls (WARN if they differ).

    python postprocessing/plots.py -g ccz fredkin --model 2local -m g iso geope grape-lbfgs \\
        -r 97277 97289 97304 97313 -b bo_none_ns25 bo_none_ns25 bo_1param_logsumthr_ns25_log bo_1param_logsumthr_ns25_log
"""

import argparse
import glob
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import rsmf
from matplotlib import pyplot as plt

sys.path.insert(0, ".")  # repo root (run from there): src, configs, paper_runs
from configs.loader import load_config
from src.settings import MODELS, SolverSettings, make_config, run_config, run_folder
from src.utils.quantum_gates import get_gate
from src.utils.utils_bo import bo_individual_cost, score_kwargs
from src.utils.utils_main import prepare_configfile
from src.utils.utils_plotting import (
    determine_fidelity,
    plot_legend,
    set_colors,
    set_grid,
    set_x_axis,
    set_y_axis,
)

jax.config.update("jax_enable_x64", True)

# Labels for -m; geope methods are read from results/geope/.
METHOD_LABELS = {
    "g": "Lie",
    "iso": "Euc",
    "geope": "GEOPE",
    "grape-adam": "Adam",
    "grape-lbfgs": "GRAPE",
}
GEOPE_METHODS = (
    "geope",
    "grape-adam",
    "grape-lbfgs",
)  # -m values, not labels (METHOD_LABELS)
GEOPE_RESULTS = "results/geope/"


def parser(description):
    """Arguments of plots.py and data.py (one entry per method in -m/-r/-b)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-g", dest="gates", nargs="+", required=True)
    parser.add_argument("-m", dest="methods", nargs="+", required=True)
    parser.add_argument("-r", dest="runs", nargs="+", required=True)
    parser.add_argument("-b", dest="bo_configs", nargs="+", required=True)
    parser.add_argument("--model", dest="model", choices=sorted(MODELS), required=True)
    return parser


def parse_args(parser):
    args = parser.parse_args()
    n = len(args.methods)
    for name in ("runs", "bo_configs"):
        if len(getattr(args, name)) != n:
            parser.error(f"-{name[0]} needs one entry per method ({n})")
    # run IDs per method and gate: "96591" for all gates or "96598,96599"
    args.gate_runs = []
    for entry in args.runs:
        ids = entry.split(",")
        if len(ids) not in (1, len(args.gates)):
            parser.error(f"-r {entry}: one ID or one per gate ({len(args.gates)})")
        args.gate_runs.append(ids * len(args.gates) if len(ids) == 1 else ids)
    return args


def geope_threshold(folder):
    """infidelity_target of a geope run from its _config.json (default if none)."""
    files = glob.glob(folder + "*_config.json")
    if files:
        return json.load(open(files[0]))["problem"]["infidelity_target"]
    return SolverSettings.break_infid


def method_label(method, folder):
    """Label of a run; iso by the cost it stored: "Euc Inv" with the phase-invariant
    cost, "Euc" with the plain one (also runs without a stored config)."""
    label = METHOD_LABELS.get(method, method)
    if method == "iso":
        files = glob.glob(folder + "*_validation.json")
        stored = json.load(open(files[0])).get("config") if files else None
        if stored and "phase_inv" in stored["COST"]["name"]:
            label += " Inv"
    return label


def run_dir(gate, method, run, bo, model):
    """Result folder of one validation and the threshold of the run."""
    if method in GEOPE_METHODS:
        g = get_gate(gate)
        folder = (
            f"{g.n_qubits}q{g.n_levels}l/{g.name}/{MODELS[model]}/{bo}/{method}/{run}/"
        )
        return GEOPE_RESULTS + folder, geope_threshold(GEOPE_RESULTS + folder)
    folder = run_folder(gate, model, method, bo, run)
    return folder, run_config(folder, gate, model, method).SOLVER["break_infid"]


def run_labels(args):
    """One label per -m entry; a label that occurs more than once gets its run id."""
    labels = [
        method_label(m, run_dir(args.gates[0], m, r[0], b, args.model)[0])
        for m, r, b in zip(args.methods, args.gate_runs, args.bo_configs)
    ]
    return [
        f"{label} {r[0]}" if labels.count(label) > 1 else label
        for label, r in zip(labels, args.gate_runs)
    ]


def output_folder(args):
    """Folder of the outputs of a run combination and the ID part of their names."""
    g0 = get_gate(args.gates[0])
    tag = "".join(f"{m}{r.replace(',', '-')}_" for m, r in zip(args.methods, args.runs))
    # one folder per run combination (the ID part of the file names)
    save_path = (
        f"./results/{args.model}/{g0.n_qubits}q{g0.n_levels}l/aggregated/{tag[:-1]}/"
    )
    os.makedirs(save_path, exist_ok=True)
    return save_path, tag


def bo_config(name, method):
    return load_config(name, config_path="configs.bo.")


def load_runs(folder):
    """Seed, infidelity curve (without nan) and data dict of every seed of a run."""
    runs = []
    for f in sorted(glob.glob(folder + "*_time_controls_*.pkl")):
        data = pd.read_pickle(f)["data"]
        infids = np.asarray(data["steps"]["infids"], dtype=float)
        runs.append((int(f.rsplit("_", 1)[1][:-4]), infids[~np.isnan(infids)], data))
    return runs


def check_and_print(runs, label, gate, method, run, bo, args):
    """Mean iterations and BO objective of the seeds of one run; WARN if the stored final
    infidelity differs from the one recomputed from the controls (with check_controls)."""
    if method in GEOPE_METHODS:
        # geope runs: default settings (dt, max_iter), forward
        config = make_config(gate, args.model, "iso")
        config.SAVE["run_name"] = method
        config.SOLVER["time_direction"] = "forward"
        config.SOLVER["break_infid"] = run_dir(gate, method, run, bo, args.model)[1]
    else:
        config = run_config(
            run_folder(gate, args.model, method, bo, run), gate, args.model, method
        )
    config, hilbertspace = prepare_configfile(
        config, bo, run, build_hilbertspace=args.check_controls
    )
    bo_cfg = bo_config(bo, method).OPTIMIZER
    g = get_gate(gate)
    objectives = []
    for _, infids, data in runs:
        controls = data["envelops"]["controls"]
        if hilbertspace is not None:
            infid = 1 - determine_fidelity(
                controls,
                config.MODEL["dt"],
                jnp.identity(g.n_levels**g.n_qubits),
                g.matrix,
                hilbertspace,
                config.MODEL["model_type"],
                config.SOLVER["time_direction"],
                config.MODEL["rabi0"],
            )
            if jnp.round(jnp.abs(infids[-1] - infid), 10) != 0.0:
                print(
                    f"WARN fid diff {jnp.abs(infids[-1] - infid):.3E} with infid {infid:.3E}"
                )
        objectives.append(
            bo_individual_cost(
                infids,
                bo_cfg["cost_type"],
                break_infid=config.SOLVER["break_infid"],
                max_iter=config.SOLVER["max_iter"],
                u_traj=controls,
                **score_kwargs(bo_cfg, config),
            )
        )
    combine = np.mean if bo_cfg.get("aggregate", "median") == "mean" else np.median
    steps = int(np.ceil(np.mean([data["steps"]["count"] for _, _, data in runs])))
    print(f"{gate:8s} {label:8s} iterations {steps:4d}  bo {combine(objectives):.6g}")


def geomean_std(curves, floor=1e-16):
    """Geometric mean and geometric std band per iteration (log10 space)."""
    logs = np.log10(np.maximum(curves, floor))
    mean, std = logs.mean(axis=0), logs.std(axis=0, ddof=1)
    return 10**mean, 10 ** (mean - std), 10 ** (mean + std)


def plot(curves, labels, name, y_min, x_max, ylabel, mean=False):
    """Infidelity per iteration: every run as a line, or (mean) the geometric mean of the
    runs (each padded with its last value) with the geometric std as band."""
    fmt = rsmf.setup("docs/template.tex")
    fig = fmt.figure(
        width_ratio=0.285, wide=True
    )  # 0.285: with the axis labels 0.33 of the text width
    ax = plt.gca()
    for color, label, runs in zip(set_colors(labels), labels, curves):
        if mean:
            length = max(len(r) for r in runs)
            padded = np.array(
                [np.pad(r, (0, length - len(r)), mode="edge") for r in runs]
            )
            centre, lower, upper = geomean_std(padded)
            ax.plot(np.arange(length), centre, color=color, label=label)
            ax.fill_between(
                np.arange(length), lower, upper, lw=0, color=color, alpha=0.15
            )
        else:
            for j, r in enumerate(runs):
                ax.plot(
                    np.arange(len(r)), r, color=color, label=label if j == 0 else None
                )
    if x_max is not None:
        set_x_axis(ax, "", x_max)
    set_y_axis(ax, "", y_min)
    if mean:
        ax.set_ylim(top=2.0)
        ax.set_xlabel("Iteration")
        ax.set_xlim(left=0)
    if ylabel:
        ax.set_ylabel("Infidelity")
    set_grid(ax)
    fig.savefig(name, format="pdf", dpi=1200, bbox_inches="tight", transparent=True)
    print(f"saved {name}")


def main():
    p = parser(__doc__.split("\n\n")[0])
    # cut the iteration axis of the mean and of the runs plots, e.g. 40
    p.add_argument("--cut-mean", type=int, dest="cut_mean")
    p.add_argument("--cut-runs", type=int, dest="cut_runs")
    p.add_argument("--no-check-controls", action="store_false", dest="check_controls")
    p.add_argument("--gate-plots", action="store_true", dest="gate_plots")
    args = parse_args(p)
    labels = run_labels(args)
    curves = {label: {} for label in labels}  # {label: {gate: [curve per seed]}}
    thresholds = {}
    for label, method, gate_runs, bo in zip(
        labels, args.methods, args.gate_runs, args.bo_configs
    ):
        for gate, run in zip(args.gates, gate_runs):
            folder, thresholds[label, gate] = run_dir(gate, method, run, bo, args.model)
            runs = load_runs(folder)
            if not runs:
                print(f"{label:10s} {gate:8s} no pickles in {folder}")
                continue
            check_and_print(runs, label, gate, method, run, bo, args)
            curves[label][gate] = [infids for _, infids, _ in runs]

    # per gate: all runs, in the gate folder (results/.../<gate>/<model type>/<BO config>/<run IDs>_/)
    for i, gate in enumerate(args.gates if args.gate_plots else []):
        ids = "".join(f"{m}{r[i]}_" for m, r in zip(args.methods, args.gate_runs))
        folder = run_dir(
            gate, args.methods[0], args.gate_runs[0][i], args.bo_configs[0], args.model
        )[0]
        save_path = "/".join(folder.split("/")[:-3]) + "/" + ids + "/"
        os.makedirs(save_path, exist_ok=True)
        y_min = 0.1 * min(
            [
                thresholds[label, gate]
                for label in labels
                if thresholds[label, gate] > 0
            ],
            default=1e-15,
        )
        plot(
            [curves[label].get(gate, []) for label in labels],
            labels,
            save_path + f"infids_runs_{ids}{get_gate(gate).name}.pdf",
            y_min,
            args.cut_runs,
            ylabel=gate in ("ccz", "w2px", "w2pz"),
        )
        plot_legend(labels, save_path + f"legend_{ids.rstrip('_')}.pdf")

    # over all gates: geometric mean, in results/<model>/<q>/aggregated/<run IDs>/
    save_path, tag = output_folder(args)
    y_min = 0.1 * min([t for t in thresholds.values() if t > 0], default=1e-15)
    plot(
        [sum(curves[label].values(), []) for label in labels],
        labels,
        save_path + f"infids_iterations_{tag[:-1]}.pdf",
        y_min,
        args.cut_mean,
        ylabel=True,
        mean=True,
    )
    plot_legend(labels, save_path + f"legend_{tag[:-1]}.pdf")


if __name__ == "__main__":
    main()
