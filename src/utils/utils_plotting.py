
import jax.numpy as jnp
import numpy as np
import rsmf
from jax.scipy.linalg import expm as expm_jax
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext

from src.utils.qmath import fidelity

wong_colors = [
    "#009E73",  # green
    "#D55E00",  # red
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#000000",
    "#56B4E9",
    "#F0E442",
    "#332288",
]

# one colour per method, independent of which methods a plot shows;
# keys are the first word of the label (METHOD_LABELS)
METHOD_COLORS = {
    "Lie": wong_colors[0],
    "GEOPE": wong_colors[2],
    "Euc": wong_colors[3],
    "Adam": wong_colors[1],
    "GRAPE": wong_colors[4],
}


def determine_fidelity(
    u_traj, dt, U_0, U_g, hilbertspace, model_type, time_direction, rabi0
):
    H0 = jnp.zeros_like(hilbertspace.operator_basis[0])
    if model_type == "2-local":
        H_d_basis = hilbertspace.operator_basis_2local
    elif model_type == "ryd":
        H_d_basis = hilbertspace.operator_basis_ryd
        for H0_i in hilbertspace.operator_basis_0_ryd:
            H0 += 1.0 * H0_i
    else:
        raise ValueError(f"control check not implemented for model_type {model_type}")
    H_d_basis = H_d_basis * jnp.pi * rabi0
    U_N = U_0

    if time_direction == "backward":
        controls = u_traj[::-1]
    else:
        controls = u_traj

    for u_s in controls:
        H = H0 + jnp.einsum("ijk, i -> jk", H_d_basis, u_s)
        exp_H = expm_jax(1.0j * dt * H)
        U_N = exp_H @ U_N

    fid = fidelity(U_N, U_g)

    return fid


def lighter(color, amount):
    """Mix a hex colour with white (amount 0: unchanged, 1: white)."""
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(rgb + (1.0 - rgb) * amount)


def set_colors(labels):
    """Colours by method name (METHOD_COLORS)
    repeated methods get lighter shades,
    other labels the remaining palette colours."""
    if isinstance(labels, int):
        return wong_colors
    others = iter(c for c in wong_colors if c not in METHOD_COLORS.values())
    colors, seen = [], {}
    for label in labels:
        name = str(label).split()[0] if str(label).split() else str(label)
        if name in METHOD_COLORS:
            n = seen.get(name, 0)
            seen[name] = n + 1
            colors.append(lighter(METHOD_COLORS[name], min(0.45 * n, 0.8)))
        else:
            colors.append(next(others, "#888888"))
    return colors


def set_y_axis(ax, title, y_min=1e-16):
    if title == "ccz" or title == "w2px" or title == "w2pz":
        ax.set_ylabel("Infidelity")

    ax.set_ylim(y_min, 1.0)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(
        FixedLocator([10**0, 10**-3, 10**-6, 10**-9, 10**-12, 10**-15])
    )
    ax.yaxis.set_major_formatter(LogFormatterMathtext())


def set_x_axis(ax, title, max_steps):
    ax.set_xlabel("Iteration")

    smallest_common_nb = max_steps
    ax.set_xlim(0, smallest_common_nb)
    ax.xaxis.set_major_locator(FixedLocator(np.linspace(0, smallest_common_nb, 6)))


def set_legend(ax, title):
    ldg = ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ldg.get_frame().set_alpha(None)
    ldg.get_frame().set_facecolor((0, 0, 0, 0.0))


def set_grid(ax):
    ax.grid(axis="y", visible=True)
    ax.tick_params(axis="y", which="both", direction="in")
    ax.tick_params(axis="x", which="both", direction="in")
    ax.spines[["right", "top"]].set_visible(False)


def plot_legend(labels, name):
    """The legend alone."""
    fmt = rsmf.setup("docs/template.tex")
    fig = fmt.figure(width_ratio=1.0, wide=True)
    colors = set_colors(labels)
    handles = [plt.Line2D([], [], color=c, label=l) for c, l in zip(colors, labels)]
    ldg = fig.legend(handles=handles, ncols=len(labels), loc="center")
    ldg.get_frame().set_alpha(None)
    ldg.get_frame().set_facecolor((0, 0, 0, 0.0))
    fig.savefig(name, format="pdf", dpi=1200, bbox_inches="tight", transparent=True)
