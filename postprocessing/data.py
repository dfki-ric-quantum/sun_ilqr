"""Statistics and table rows of the iterations and exec time to the threshold per method,
paired by (gate, seed). Called by postprocessing/postprocess.py.

Prints per method the success rate, mean [95 % CI] and peak memory,
and per method pair the ratio of the means, wins/ties/losses and the Wilcoxon p value.
Writes table_<run IDs>.tex (rows of the results table, first method of -m is the reference)
into the folder of plots.py.
"""

import glob
import itertools
import json
import sys

import numpy as np
import pandas as pd
import scipy.stats as st

sys.path.insert(0, ".")  # repo root (run from there): src, configs, paper_runs

from plots import load_runs, output_folder, parse_args, parser, run_dir, run_labels

from src.settings import run_config
from src.utils.quantum_gates import get_gate

N_BOOT = 10000  # bootstrap resamples
BOOT_SEED = 0


def load_iterations(args):
    """{(label, gate, seed): iterations},
    {...: solved}, {...: exec time per iteration},
    {(label, gate): peak RSS of the validation [GB], if logged},
    {(label, gate, seed): exec time to the threshold, the whole run if unsolved},
    {(label, gate): setup + compile time of the validation}."""
    its, solved, taus, rss, execs, compiles = {}, {}, {}, {}, {}, {}
    for method, gate_runs, bo, label in zip(
        args.methods, args.gate_runs, args.bo_configs, run_labels(args)
    ):
        for gate, run in zip(args.gates, gate_runs):
            folder, threshold = run_dir(gate, method, run, bo, args.model)
            runs = load_runs(folder)
            if not runs:
                print(f"{label:7s} {gate:8s} no pickles in {folder}")
                continue
            for seed, infids, data in runs:
                hit = np.nonzero(infids <= threshold)[0]
                key = (label, gate, seed)
                solved[key] = len(hit) > 0
                its[key] = hit[0] if len(hit) else len(infids)
                td = data["time_dict"]
                taus[key] = td["exec_time"] / max(td["n_iter"], 1)
                execs[key] = hit[0] * taus[key] if len(hit) else td["exec_time"]
                compiles[(label, gate)] = (
                    compiles.get((label, gate), 0.0)
                    + td.get("setup_time", 0.0)
                    + td.get("compile_time", 0.0)
                )
            files = glob.glob(folder + "*_validation.json")
            peak = (
                json.load(open(files[0]))["timing"].get("peak_rss_gb")
                if files
                else None
            )
            if peak is not None:
                rss[(label, gate)] = peak
    return its, solved, taus, rss, execs, compiles


def pair_stats(values, solved, a, b, gates):
    """Statistics of method A against B, for the terminal output and the table."""
    keys = sorted(
        {k[1:] for k in values if k[0] == a and k[1] in gates}
        & {k[1:] for k in values if k[0] == b and k[1] in gates}
    )
    va = np.array([values[(a, *k)] for k in keys], float)
    vb = np.array([values[(b, *k)] for k in keys], float)
    sums, counts = per_seed(va - vb, keys)  # Wilcoxon over the seeds, n = seeds
    diff = sums / counts
    p = st.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    # sign test on the same differences, as a check
    # to check the symmetry assumption of the sign test
    # (Benavoli et al. 2016). Seeds without a difference are left out
    pos, neg = int(np.sum(diff > 0)), int(np.sum(diff < 0))
    p_sign = st.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
    wins, ties = np.sum(va < vb), np.sum(va == vb)
    return dict(
        n=len(keys),
        ratio=va.mean() / vb.mean(),
        wins=wins,
        ties=ties,
        losses=np.sum(va > vb),
        p=p,
        p_sign=p_sign,
        seeds_a=neg,  # seeds on which A has the smaller mean
        seeds_b=pos,
        unsolved=sum(not solved[(a, *k)] or not solved[(b, *k)] for k in keys),
    )


def print_pairs(values, solved, pairs, scopes, per_gate):
    print(
        f"  {'A':7s} {'B':7s} {'gate':8s} {'n':>3s} | "
        f"{'ratio of means A/B':18s} | {'A wins/ties/B wins':18s} | "
        f"{'Wilcoxon p':>10s} | {'seeds A/B':>9s} | {'sign p':>8s}"
    )
    for a, b in pairs:
        for name, gs in scopes:
            r = pair_stats(values, solved, a, b, gs)
            print(
                f"  {a:7s} {b:7s} {name:8s} {r['n']:3d} | "
                f"  {r['ratio']:6.2f}{'':10s} | "
                f"{r['wins']:3d} / {r['ties']:3d} / {r['losses']:3d}      | "
                f"{r['p']:10.1e} | "
                f"{r['seeds_a']:4d}/{r['seeds_b']:<4d} | {r['p_sign']:8.1e}"
            )
        if per_gate:
            print()


def compared_pairs(labels, solved, gates):
    """Method pairs with fewer than half of their pairs unsolved."""
    pairs = []
    for a, b in itertools.combinations(labels, 2):
        keys = {k[1:] for k in solved if k[0] == a and k[1] in gates} & {
            k[1:] for k in solved if k[0] == b and k[1] in gates
        }
        unsolved = sum(not solved[(a, *k)] or not solved[(b, *k)] for k in keys)
        if 2 * unsolved < len(keys):
            pairs.append((a, b))
    return pairs


def tex_p(p):
    """p value for the table as the nearest power of ten, log10(p) rounded."""
    if any(t / 10**0.5 <= p < t * 10**0.5 for t in (0.05 / 6, 0.05 / 4, 0.05 / 2)):
        return tex_p_full(p)
    return rf"$10^{{{int(np.floor(np.log10(p) + 0.5))}}}$"


def tex_p_full(p):
    """p value with one decimal of the mantissa."""
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def tex_seconds(x):
    # three significant digits, trailing zeros kept (2.00, not 2)
    return f"{x:.0f}" if x >= 100 else f"{x:#.3g}".rstrip(".")


def per_seed(values, keys):
    """Sum and count of values per seed; keys = (gate, seed) in the order of values."""
    seeds = np.array([k[1] for k in keys])
    unique = np.unique(seeds)
    return (
        np.array([values[seeds == s].sum() for s in unique]),
        np.array([np.sum(seeds == s) for s in unique]),
    )


def mean_ci(values, keys):
    """Mean over the runs and t-based 95 % CI of the per-seed means."""
    sums, counts = per_seed(values, keys)
    means = sums / counts
    half = st.sem(means) * st.t.ppf(1.95 / 2.0, len(means) - 1)
    return values.mean(), values.mean() - half, values.mean() + half


def ratio_boot(a, b, keys):
    """Bootstrap 95 % CI of mean(a) / mean(b) over the seeds: all gates of a seed
    stay together, as a seed's runs on different gates are not independent. Own
    generator: the same values give the same CI in the output and the table."""
    sums_a, _ = per_seed(a, keys)
    sums_b, _ = per_seed(b, keys)
    rng = np.random.default_rng(BOOT_SEED)
    picks = rng.integers(0, len(sums_a), (N_BOOT, len(sums_a)))
    return np.percentile(
        sums_a[picks].sum(axis=1) / sums_b[picks].sum(axis=1), [2.5, 97.5]
    )


def table_pair(values, solved, ref, label, gates, ties=True):
    """Columns wins/ties of the reference, p of one method against the reference.
    '--' if at least half of the pairs have an unsolved run (as compared_pairs)."""
    r = pair_stats(values, solved, ref, label, gates)
    if 2 * r["unsolved"] >= r["n"]:
        return ["--"] * 2
    # wins/ties of the reference against M (the rate is in stats_<run IDs>.csv)
    # without ties (exec time: no exact ties at this precision)
    # a tie would be reported in the output
    if not ties and r["ties"]:
        print(
            f"WARNING: {r['ties']} tied runs {label} vs {ref} in a column without ties"
        )
    return [f"{r['wins']}/{r['ties']}" if ties else f"{r['wins']}", tex_p(r["p"])]


def print_gate_check(labels, gates, its, execs):
    """Plausibility check of the pooling:
    prints only gates that differ from the pooled result of the first method / M."""
    ref = labels[0]
    for label in labels[1:]:
        for name, values in (("iterations", its), ("exec time", execs)):
            keys = sorted(
                {k[1:] for k in values if k[0] == ref and k[1] in gates}
                & {k[1:] for k in values if k[0] == label and k[1] in gates}
            )
            a = np.array([values[(ref, *k)] for k in keys], float)
            b = np.array([values[(label, *k)] for k in keys], float)
            pooled = a.mean() / b.mean()
            lo, hi = ratio_boot(a, b, keys)
            for gate in gates:
                where = np.array([k[0] == gate for k in keys])
                r = a[where].mean() / b[where].mean()
                g_lo, g_hi = ratio_boot(
                    a[where], b[where], [k for k in keys if k[0] == gate]
                )
                flip = (r < 1) != (pooled < 1)
                weaker = g_lo > hi if pooled < 1 else g_hi < lo
                if flip or weaker:
                    print(
                        f"gate differs from pooled: {ref}/{label} {name} {gate} "
                        f"{r:.2f} [{g_lo:.2f}, {g_hi:.2f}], pooled {pooled:.2f} "
                        f"[{lo:.2f}, {hi:.2f}] ({'direction' if flip else 'weaker'})"
                    )


def write_stats(args, labels, gates, its, solved, execs):
    """Unrounded values behind the table as stats_<run IDs>.csv next to it."""
    ref = labels[0]
    rows = []
    for name, values in (("iterations", its), ("exec time [s]", execs)):
        for label in labels:
            ks = sorted(k[1:] for k in values if k[0] == label and k[1] in gates)
            v = np.array([values[(label, *k)] for k in ks], float)
            m, lo, hi = mean_ci(v, ks)
            row = dict(
                quantity=name,
                method=label,
                runs=len(ks),
                solved=sum(solved[(label, *k)] for k in ks),
                mean=m,
                mean_ci_lo=lo,
                mean_ci_hi=hi,
            )
            if label != ref:
                r = pair_stats(values, solved, ref, label, gates)
                row.update(
                    ratio_vs_ref=1 / r["ratio"],
                    ref_wins=int(r["wins"]),
                    ties=int(r["ties"]),
                    ref_losses=int(r["losses"]),
                    p_wilcoxon=r["p"],
                    p_sign=r["p_sign"],
                    unsolved_pairs=int(r["unsolved"]),
                )
            rows.append(row)
    save_path, tag = output_folder(args)
    name = save_path + f"stats_{tag[:-1]}.csv"
    pd.DataFrame(rows).to_csv(name, index=False)
    print(f"saved {name}")


def write_table(
    args, labels, gates, its, solved, execs, compiles, rss, bonferroni, alpha
):
    """The rows of the results table as a .tex file."""
    ref = labels[0]
    keys_of = {
        label: sorted(k[1:] for k in its if k[0] == label and k[1] in gates)
        for label in labels
    }
    method, gate_runs, bo = args.methods[0], args.gate_runs[0], args.bo_configs[0]
    folder = run_dir(args.gates[0], method, gate_runs[0], bo, args.model)[0]
    # number of time steps T of the paper: N of the code - 1
    N = run_config(folder, args.gates[0], args.model, method).SOLVER["N"] - 1
    g0 = get_gate(args.gates[0])
    rows, iter_means, exec_means = [], [], []
    for label in labels:
        ks = keys_of[label]
        iters = np.array([its[(label, *k)] for k in ks], float)
        times = np.array([execs[(label, *k)] for k in ks], float)
        m, lo, hi = mean_ci(iters, ks)
        iter_means.append(f"{m:.2f}")
        exec_means.append(tex_seconds(times.mean()))
        # exec time of a single run, mean over all runs: t-based CI over the per-seed means,
        # as for the iterations. Half width with the decimals of the mean.
        _, e_lo, e_hi = mean_ci(times, ks)
        e_dec = len(exec_means[-1].split(".")[1]) if "." in exec_means[-1] else 0
        if label == ref:
            iter_cols = time_cols = ["--"] * 2
        else:
            iter_cols = table_pair(its, solved, ref, label, gates)
            time_cols = table_pair(execs, solved, ref, label, gates, ties=False)
        comp = [compiles[(label, g)] for g in gates if (label, g) in compiles]
        ram = [rss[(label, g)] for g in gates if (label, g) in rss]
        rows.append(
            [
                str(g0.n_qubits),
                str(N),
                label,
                f"{sum(solved[(label, *k)] for k in ks)}/{len(ks)}",
                # t-based CI, symmetric: mean +- half width
                rf"${iter_means[-1]} \pm {(hi - lo) / 2:.2f}$",
                *iter_cols,
                rf"${exec_means[-1]} \pm {(e_hi - e_lo) / 2:.{e_dec}f}$",
                *time_cols,
                # maximum over the gates: what one gate needs at most
                tex_seconds(np.max(comp)) if comp else "--",
                f"{np.max(ram):.2f}" if ram else "--",
            ]
        )

    # the smallest mean iterations and mean exec time of the configuration in bold,
    # only if the Wilcoxon test confirms it at the Bonferroni threshold alpha
    # for the reference against every compared method,
    # for another method against the reference (the only test of that method).
    # Pairs left out ('--', too many unsolved runs) do not count.
    def p_vs_ref(values, label):
        r = pair_stats(values, solved, ref, label, gates)
        return None if 2 * r["unsolved"] >= r["n"] else r["p"]

    for col, means, values in (
        (4, iter_means, its),
        (5 + len(iter_cols), exec_means, execs),
    ):
        best = min(means, key=float)
        if means.count(best) > 1:
            continue
        winner = labels[means.index(best)]
        if winner == ref:
            ps = [p_vs_ref(values, label) for label in labels[1:]]
            significant = all(p < alpha for p in ps if p is not None)
        else:
            p_w = p_vs_ref(values, winner)
            significant = p_w is not None and p_w < alpha
        if not significant:
            print(
                f"not bold: smallest mean {winner} in column {col} is not significant (alpha {alpha:.2g})"
            )
            continue
        for row, mean in zip(rows, means):
            if mean == best:
                if row[col].startswith("$"):  # mean +- CI in math mode
                    row[col] = rf"$\mathbf{{{mean}}}" + row[col][1 + len(mean) :]
                else:
                    row[col] = rf"\textbf{{{mean}}}" + row[col][len(mean) :]
    save_path, tag = output_folder(args)
    name = save_path + f"table_{tag[:-1]}.tex"
    with open(name, "w") as f:
        f.write(
            f"% {args.model}, T = {N}, {g0.n_qubits}q, gates {' '.join(gates)}; "
            f"runs {' '.join(args.runs)}\n"
            f"% All values over all seeds of a row, compile and RAM maximum over the "
            f"gates. {ref} wins/ties = runs in which {ref} is better / equal\n"
            f"% (unrounded values and ratios of means: stats_*.csv);\n"
            f"% p = Wilcoxon signed-rank test against {ref} on the per-seed mean "
            f"differences (n = seeds). {bonferroni}.\n"
            f"% Bold: smallest mean iterations and mean exec. of the configuration, if significant at the Bonferroni threshold\n"
            f"% ({ref}: against every compared method; another method: against {ref}).\n"
            f"% Mean exec. = exec time of a single run (one seed of one gate), mean over all runs. Runs that "
            f"do not reach the threshold count at their cap: iterations max_iter + 1, whole exec time.\n"
            f"% Columns: q & T & Method & Success & Mean iter. +- 95 % CI & "
            f"{ref} wins/ties & p & Mean exec. [s] & {ref} wins & p & Compile [s] & RAM [GB]\n"
        )
        for row in rows:
            f.write(" & ".join(row) + r" \\" + "\n")
    print(f"saved {name}\n")


def main():
    p = parser(__doc__.split("\n\n")[0])
    p.add_argument(
        "--per-gate", action="store_true", help="also print every gate, not only all"
    )
    args = parse_args(p)
    its, solved, taus, rss, execs, compiles = load_iterations(args)
    labels = list(dict.fromkeys(k[0] for k in its))
    gates = [g for g in args.gates if any(k[1] == g for k in its)]
    per_gate = [(g, (g,)) for g in gates]
    scopes = [("all", tuple(gates))] + (per_gate if args.per_gate else [])

    print("\nsuccess rate (threshold reached)")
    for label in labels:
        everything = all(solved[k] for k in solved if k[0] == label)
        for name, gs in scopes if everything else [("all", tuple(gates))] + per_gate:
            ks = [k for k in solved if k[0] == label and k[1] in gs]
            s = sum(solved[k] for k in ks)
            print(f"  {label:7s} {name:8s} {s:3d}/{len(ks):3d} = {s / len(ks):6.1%}")

    print(
        "\nmean over the seeds: iterations [95 % CI] (max), exec of a run [s]; compile [s] per gate"
    )
    for label in labels:
        for name, gs in scopes:
            ks = [k for k in its if k[0] == label and k[1] in gs]
            iters = np.array([its[k] for k in ks], float)
            times = np.array([execs[k] for k in ks], float)
            m, lo, hi = mean_ci(iters, [k[1:] for k in ks])
            comp = [compiles[(label, g)] for g in gs if (label, g) in compiles]
            print(
                f"  {label:7s} {name:8s}   {m:8.2f} [{lo:.2f}, {hi:.2f}] ({iters.max():.0f})  "
                f"  {times.mean():10.4g}  {np.mean(comp):8.3g}"
            )

    print(
        "\npaired comparisons, iterations to the threshold: A vs B "
        "(A better if ratio < 1)"
    )
    pairs = compared_pairs(labels, solved, tuple(gates))
    # Bonferroni over this analysis:
    # each method against the reference (first method),
    # for iterations and exec time (the same in the output and the table)
    n_tests = 2 * sum(labels[0] in pair for pair in pairs)
    alpha = 0.05 / max(n_tests, 1)
    bonferroni = (
        f"Bonferroni threshold for {n_tests} tests against {labels[0]}: p < {alpha:.1e}"
    )
    print_pairs(its, solved, pairs, scopes, args.per_gate)
    print(bonferroni)

    print("\npeak memory (RSS of a validation) [GB], mean [min, max] over the gates")
    for label in labels:
        for name, gs in scopes:
            r = [rss[(label, g)] for g in gs if (label, g) in rss]
            if not r:
                print(f"  {label:7s} {name:8s} n/a")
                continue
            print(
                f"  {label:7s} {name:8s} {np.mean(r):6.2f} [{min(r):6.2f}, {max(r):6.2f}]"
                f"  ({len(r)}/{len(gs)} gates)"
            )

    print("\nexec time per iteration tau [ms], median")
    for label in labels:
        for name, gs in scopes:
            t = np.array([taus[k] for k in taus if k[0] == label and k[1] in gs]) * 1e3
            print(f"  {label:7s} {name:8s} {np.median(t):7.2f}")

    print(
        "\npaired comparisons, exec time to the threshold: A vs B "
        "(A better if ratio < 1; p assumes identical technical conditions)"
    )
    print_pairs(execs, solved, pairs, scopes, args.per_gate)
    print(bonferroni + "\n")

    print_gate_check(labels, gates, its, execs)
    write_table(
        args, labels, gates, its, solved, execs, compiles, rss, bonferroni, alpha
    )
    write_stats(args, labels, gates, its, solved, execs)


if __name__ == "__main__":
    main()
