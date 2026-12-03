"""Plots of the smoothed-control results (IBM-like transmons, Sec. IV D, App. K),
run IDs in reproduction/paper_runs.py,
model from the config stored in the run folders.

    python postprocessing/plots_smoothed.py [n]               settings figures
    python postprocessing/plots_smoothed.py [n] --selected    summary of the runs in RUNS_IBM

n = 0 (default): the paper runs; n > 0: the reproduced runs (run ID 10 * <paper run ID> + n).
Per example in results/ibm/<q>/<gate>/ibm/<BO config>/:
  summary_best_*.pdf  overview of the shown run per method (not in the paper)
  settings_<m>.pdf    per method the four BO settings side by side, to choose a run by eye
Time order (checked against the stored infidelity, printed per run):
Euc (forward) step j uses the amplitude w_j;
Lie (g_d, backward) right-multiplies in algorithm order, so physical step j uses w_{T-1-j},
the amplitudes on the grid are P_j = w_{T-j} and the rates -u[::-1].
"""

import argparse
import glob
import itertools
import os
import sys

sys.path.insert(0, ".")
import jax

jax.config.update("jax_enable_x64", True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rsmf
from scipy.linalg import expm

from reproduction.paper_runs import RUNS_IBM, RUNS_IBM_SETTINGS
from src.settings import add_settings_args, config_from_args
from src.utils.utils_main import prepare_configfile, prepare_model_cost
from src.utils.utils_plotting import METHOD_COLORS, set_grid, set_y_axis

CASES = [
    ("1q2l", "ix_conj", 2, 1),
    ("1q3l", "ixl3_conj", 2, 1),
    ("2q2l", "xz_conj", 2, 30),
    ("2q3l", "xzl3_conj", 0, 30),
]
SETTINGS = (
    "glibc_old",
    "zero_old",
    "glibc_new",
    "zero_new",
)  # order of RUNS_IBM_SETTINGS
NAMES = {"euc": "Euc", "inv": "Euc Inv", "lie": "Lie"}

METHOD_COL = {
    "lie": METHOD_COLORS["Lie"],
    "inv": METHOD_COLORS["Euc"],
    "euc": METHOD_COLORS["GRAPE"],
}  # colors

# several runs of one method (the four BO settings): green, blue, orange, purple
RUN_COLS = [METHOD_COLORS[k] for k in ("Lie", "GEOPE", "Euc", "GRAPE")]


def load_model(folder):
    """Hamiltonian, time step, states, drive labels and colors of the model stored in a run folder."""
    pa = argparse.ArgumentParser()
    add_settings_args(pa)
    cfg, hs = prepare_configfile(
        config_from_args(pa.parse_args(["--from", folder]), pa)
    )
    model, _ = prepare_model_cost(cfg, hs)
    nq, nl = model.n_qubits, model.n_levels
    states = ["".join(map(str, s)) for s in itertools.product(range(nl), repeat=nq)]
    N = len(states)
    m = dict(
        H0=np.asarray(model.H0),
        Hd=np.asarray(model.Hd),
        dt=cfg.MODEL["dt"],
        A=1 / (2 * cfg.MODEL["rabi0"]),
        nq=nq,
        nl=nl,
        N=N,
        states=states,
        G=np.asarray(cfg.COST["Gx_f"]),
    )
    # drive labels: drives 2j, 2j+1 are X, Y on tensor factor nq-1-j
    # (2q: drives 0, 1 = I x X, I x Y on the second qubit).
    # Qubits numbered by tensor position from 1, as in the state labels |q1 q2>; 1q: no index.
    m["drives"] = [
        f"{p}_{nq - k // 2}" if nq > 1 else p for k, p in enumerate(["X", "Y"] * nq)
    ]
    m["order"] = sorted(
        range(2 * nq), key=lambda k: (nq - k // 2, k % 2)
    )  # legend in qubit order X_1, Y_1, X_2, Y_2
    # drives in legend order X_1, Y_1, X_2, Y_2: orange, purple, green, blue;
    # populations green, orange, blue, purple;
    # two controls: first blue, second green; states |0> blue, |1> green, |2> orange
    m["drive_cols"] = [
        METHOD_COLORS[k]
        for k in (("GEOPE", "Lie") if nq == 1 else ("Euc", "GRAPE", "Lie", "GEOPE"))
    ]
    m["state_cols"] = [
        METHOD_COLORS[k]
        for k in (
            ("GEOPE", "Lie", "Euc") if nq == 1 else ("Lie", "Euc", "GEOPE", "GRAPE")
        )
    ]
    # computational states; one qubit: all levels, so the leakage level |2> is visible
    m["comp"] = (
        list(range(N))
        if nq == 1
        else [k for k in range(N) if max(map(int, states[k])) <= 1]
    )
    return m


def load_run(pkl, method, m, label):
    """Infidelity curve, rates u, amplitudes w on the time grid t and populations P from |0...0> of a stored run."""
    d = pd.read_pickle(pkl)["data"]
    u = np.asarray(d["envelops"]["controls"], float).reshape(
        len(d["envelops"]["controls"]), -1
    )
    inf = np.asarray(d["steps"]["infids"], float)
    inf = inf[~np.isnan(inf)]
    # amplitudes on the time grid t_0..t_T: Euc (forward) U_{j+1} = E(w_j) U_j with w_0 = 0, w_{j+1} = w_j + dt u_j;
    # Lie (g_d, backward) U_{k+1} = U_k E(w_k) in algorithm order
    # amplitudes P_j = w_{T-j} (P_0 = w_T, not 0), rates -u[::-1], and step j uses P_{j+1}.
    dt = m["dt"]
    w_alg = np.vstack([np.zeros(u.shape[1]), dt * np.cumsum(u, 0)])
    if method == "lie":
        u, w, shift = -u[::-1], w_alg[::-1], 1
    else:
        w, shift = w_alg, 0
    U = np.eye(m["N"], dtype=complex)
    P = [np.abs(U[:, 0]) ** 2]
    for k in range(u.shape[0]):
        U = (
            expm(1j * dt * (m["H0"] + np.einsum("ijk,i->jk", m["Hd"], w[k + shift])))
            @ U
        )
        P.append(np.abs(U[:, 0]) ** 2)
    print(
        f"{label}: infidelity of the plotted pulse {1 - abs(np.trace(U.conj().T @ m['G'])) / m['N']:.3e}, "
        f"stored {inf[-1]:.3e}"
    )
    return dict(
        method=method,
        label=label,
        run=pkl.split("/")[-2],
        inf=inf,
        u=u,
        w=w,
        t=np.arange(w.shape[0]) * dt,
        P=np.array(P),
    )


def legend(ax, ncols, order=None):
    """one row above the axes, frame as set_legend."""
    h, lb = ax.get_legend_handles_labels()
    if order:
        h, lb = [h[i] for i in order], [lb[i] for i in order]
    l = ax.legend(
        h,
        lb,
        ncols=ncols,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.6,
        borderpad=0.3,
    )
    l.get_frame().set_alpha(None)
    l.get_frame().set_facecolor((0, 0, 0, 0.0))


def summary(runs, m, out, title, rot_c, rot_ref, one_method=False):
    """Overview figure in the style of the paper panels
    Top row: infidelity of all runs.
    Below one column per run with amplitudes, rates and populations.
    Above each column: end infidelity, N_rot, R/R_sin and BO score."""
    fmt = rsmf.setup("docs/template.tex")
    nc = len(runs)

    fig = fmt.figure(width_ratio=1.0, wide=True)
    fig.set_size_inches(3.0 * nc, 10.0)
    gs = fig.add_gridspec(
        5, nc, hspace=0.45, wspace=0.3, height_ratios=[1.2, 0.4, 1, 1, 1]
    )
    cols = RUN_COLS if one_method else [METHOD_COL[r["method"]] for r in runs]
    axi = fig.add_subplot(gs[0, :])
    for r, col in zip(runs, cols):
        axi.plot(
            np.arange(len(r["inf"])),
            np.maximum(r["inf"], 1e-16),
            color=col,
            label=r["label"],
        )
    axi.set_xlabel("Iteration")
    set_y_axis(axi, "", 1e-16)
    axi.set_ylabel("Infidelity")
    legend(axi, nc)
    set_grid(axi)
    axi.set_title(title.replace("_", "\\_"), pad=18, fontsize="small")
    for j, r in enumerate(runs):
        t, w, u, P, inf = r["t"], r["w"], r["u"], r["P"], r["inf"]
        T = t[-1]
        R = (
            np.sum(np.diff(u, axis=0) ** 2)
            / m["dt"]
            / (np.pi**6 * m["A"] ** 2 / (8 * T**5))
        )
        nrot = np.sum(np.abs(w)) * m["dt"] / m["A"]
        score = (
            -np.log10(max(inf[-1], 1e-16) / 1e-16)
            - rot_c * np.log10(max(1, nrot / rot_ref))
            - 0.25 * np.log10(R)
        )
        info = "\n".join(
            [
                r["label"],
                f"run {r['run']}",
                f"end {inf[-1]:.1e}",
                f"$N_\\mathrm{{rot}}$ {nrot:.1f}",
                f"$R/R_{{\\sin}}$ {R:.2f}",
                f"score {score:.2f}",
            ]
        )
        ax = fig.add_subplot(gs[1, j])
        ax.axis("off")
        ax.text(
            0.5,
            1.0,
            info,
            ha="center",
            va="top",
            fontsize="x-small",
            transform=ax.transAxes,
        )
        for row, ylabel, x, y, labels in (
            (2, "Amplitude", t, w, [f"$u^{{{m['drives'][k]}}}$" for k in m["order"]]),
            (
                3,
                "Rate",
                t[:-1],
                u,
                [f"$\\dot{{u}}^{{{m['drives'][k]}}}$" for k in m["order"]],
            ),
        ):
            ax = fig.add_subplot(gs[row, j])
            for i, (k, lab) in enumerate(zip(m["order"], labels)):
                ax.plot(x, y[:, k], color=m["drive_cols"][i], label=lab)
            ax.set_xlim(0, T)
            if j == 0:
                ax.set_ylabel(ylabel)
            legend(ax, len(m["order"]))
            set_grid(ax)
        ax = fig.add_subplot(gs[4, j])
        for i, k in enumerate(m["comp"]):
            ax.plot(
                t,
                P[:, k],
                color=m["state_cols"][i % len(m["state_cols"])],
                label=rf"$|{m['states'][k]}\rangle$",
            )
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0, T)
        ax.set_xlabel("Time in ns")
        if j == 0:
            ax.set_ylabel("Population")
        legend(ax, len(m["comp"]))
        set_grid(ax)
    fig.savefig(out, format="pdf", dpi=1200, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("saved", out)


def main():
    args = [a for a in sys.argv[1:] if a != "--selected"]
    selected = "--selected" in sys.argv
    n = int(args[0]) if args else 0
    rid = lambda i: i if n == 0 else 10 * i + n  # paper run ID -> run ID used here
    tag = f"_reprod{n}" if n else ""
    for q, gate, rot_c, rot_ref in CASES:

        def pkls(method, ids):
            folder = "g_d" if method == "lie" else "iso_d"
            return [
                glob.glob(
                    f"results/ibm/{q}/{gate}/ibm/*/{folder}/{rid(i)}/*_time_controls_16.pkl"
                )
                for i in ids
            ]

        # the shown run per method: summary
        if selected:
            best = {k: pkls(k, [RUNS_IBM[q][k]])[0] for k in ("euc", "inv", "lie")}
            if not all(best.values()):
                continue
            best = {k: f[0] for k, f in best.items()}
            base = os.path.dirname(
                os.path.dirname(os.path.dirname(best["lie"]))
            )  # results/ibm/<q>/<gate>/ibm/<BO config>
            m = load_model(os.path.dirname(best["euc"]))
            runs = [load_run(best[k], k, m, NAMES[k]) for k in ("euc", "inv", "lie")]
            ids = "_".join(
                f"{f}{rid(RUNS_IBM[q][k])}"
                for f, k in (("iso", "euc"), ("inv", "inv"), ("g", "lie"))
            )
            summary(
                runs,
                m,
                f"{base}/summary_best_{ids}.pdf",
                f"{q} {gate}, best per method{tag}",
                rot_c,
                rot_ref,
            )
            continue

        # per method the four BO settings side by side.
        for k in ("lie", "inv", "euc"):
            files = pkls(k, RUNS_IBM_SETTINGS[q][k])
            if not all(files):
                continue
            ms = load_model(os.path.dirname(files[0][0]))
            base = os.path.dirname(os.path.dirname(os.path.dirname(files[0][0])))
            runs = [
                load_run(f[0], k, ms, s.replace("_", " "))
                for f, s in zip(files, SETTINGS)
            ]
            summary(
                runs,
                ms,
                f"{base}/settings_{k}{tag}.pdf",
                f"{q} {gate}, {k}, four BO settings{tag}",
                rot_c,
                rot_ref,
                one_method=True,
            )
    print("done")


if __name__ == "__main__":
    main()
