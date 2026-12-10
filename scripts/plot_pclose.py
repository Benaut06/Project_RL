"""ONE plot: a metric vs a parameter (P_CLOSE by default, P_FULL, MAX_CLOSED or DEFAULT_CAP).
One curve per method; error bars = +/- std across seeds.

Usage (from project root):
    python scripts/plot_pclose.py outputs/eval_pclose/runs.csv                      # x = P_CLOSE
    python scripts/plot_pclose.py outputs/eval_pfull/runs.csv --x p_full
    python scripts/plot_pclose.py outputs/eval_maxclosed/runs.csv --x max_closed
    python scripts/plot_pclose.py outputs/eval_cap/runs.csv --x default_cap
    python scripts/plot_pclose.py a/runs.csv b/runs.csv --x p_full --fix p_close=0.1 max_closed=2
    python scripts/plot_pclose.py outputs/eval_pclose/runs.csv outputs/eval_pclose_dqn/runs.csv
    python scripts/plot_pclose.py outputs/eval_pclose/runs.csv --metric trip_duration
    python scripts/plot_pclose.py outputs/eval_pclose/runs.csv --metric mean_waiting_time --logy
    python scripts/plot_pclose.py outputs/eval_pclose/runs.csv --methods fixed_k1 greedy_all maxpressure dqn

--metric : any column in runs.csv (default time_loss), or completion_% (arrived / vehicles in route file).
Files should come from evaluate.py (p_close column; p_full, max_closed and default_cap columns for other
sweeps). If a file mixes multiple values of another parameter, the script stops and asks you to
fix it with --fix. Multiple files are merged; if the same row (method, params, seed) appears
twice, the last one is kept.
Output: outputs/plots/pclose_comparison.png (x = p_close), pfull_comparison.png, maxclosed_comparison.png
        or defaultcap_comparison.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROU = os.path.join("data", "sumo", "grid.rou.xml")
PARAMS = ["p_close", "p_full", "max_closed", "default_cap"]
XLABEL = {"p_close": "P_CLOSE", "p_full": "P_FULL", "max_closed": "MAX_CLOSED", "default_cap": "DEFAULT_CAP"}
DEFAULT_OUT = {"p_close": "pclose_comparison.png", "p_full": "pfull_comparison.png",
               "max_closed": "maxclosed_comparison.png", "default_cap": "defaultcap_comparison.png"}
LABELS = {
    "time_loss": "mean delay per arrived vehicle (s)",
    "trip_duration": "mean trip duration (s)",
    "trip_wait": "mean waiting time per vehicle (s)",
    "mean_waiting_time": "mean instantaneous waiting time (s, sumo-rl)",
    "mean_speed_kmh": "mean speed (km/h)",
    "mean_stopped": "stopped vehicles (mean)",
    "mean_vehicles": "vehicles in the network (mean)",
    "completion_%": "completion rate (%)",
    "closed_edges_mean": "closed roads (mean)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=[os.path.join("outputs", "eval_pclose", "runs.csv")])
    ap.add_argument("--x", choices=PARAMS, default="p_close", help="parameter on x-axis")
    ap.add_argument("--fix", nargs="*", default=[], metavar="PARAM=VALUE",
                    help="fix other params, e.g. --fix p_close=0.1 max_closed=2")
    ap.add_argument("--metric", default="time_loss")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--logy", action="store_true", help="log scale")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    xcol = args.x

    # merge CSVs and deduplicate repeated runs
    d = pd.concat([pd.read_csv(p) for p in args.paths], ignore_index=True)
    if "p_close" not in d.columns:
        sys.exit("No p_close column: run evaluate.py with --p-close (sweep version).")
    for c in PARAMS:
        if c not in d.columns:
            d[c] = np.nan                                  # old files without p_full / max_closed
    if d[xcol].dropna().empty:
        sys.exit(f"Column {xcol} is empty: run evaluate.py with the matching sweep option.")
    keys = [c for c in ["method", "closures"] + PARAMS + ["seed"] if c in d.columns]
    d = d.drop_duplicates(subset=keys, keep="last")

    # compute completion rate from total vehicles in route file if available
    n_total = open(ROU).read().count("<vehicle ") if os.path.exists(ROU) else None
    if n_total:
        d["completion_%"] = d["arrived"] / n_total * 100
    if args.metric not in d.columns:
        sys.exit(f"Unknown metric: {args.metric}. Available columns: {list(d.columns)}")

    for item in args.fix:                                  # --fix p_close=0.1
        col, _, val = item.partition("=")
        if col not in PARAMS or not val:
            sys.exit(f"--fix expects PARAM=VALUE with PARAM in {PARAMS} (got: {item})")
        d = d[np.isclose(d[col].astype(float), float(val))]
    if xcol != "p_close":
        d = d.dropna(subset=[xcol])                        # drop episodes with no closures
    if d.empty:
        sys.exit("No rows left after filtering.")

    # make sure non-plotted sweep params don't have multiple unfixed values
    other = {}
    for c in PARAMS:
        if c == xcol:
            continue
        vals = sorted(d[c].dropna().unique())
        if len(vals) > 1:
            sys.exit(f"File has multiple values for {c}: {[float(v) for v in vals]}. "
                     f"Fix one with  --fix {c}=<value>")
        if vals:
            other[c] = vals[0]
    if args.methods:
        d = d[d["method"].isin(args.methods)]

    xlabel = XLABEL[xcol]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    # plot mean + std across seeds for each method
    for method, g in d.groupby("method"):
        s = g.groupby(xcol)[args.metric].agg(["mean", "std"])
        sd = s["std"].fillna(0)
        yerr = [sd.clip(upper=0.9 * s["mean"].abs()).values, sd.values] if args.logy else sd
        ax.errorbar(s.index, s["mean"], yerr=yerr, marker="o", capsize=3, label=method)
    if args.logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(LABELS.get(args.metric, args.metric))
    ax.grid(alpha=0.3)
    xs = sorted(d[xcol].dropna().unique())
    if xcol != "p_close" and len(xs) <= 8:
        ax.set_xticks(xs)                                  # values actually tested
    ax.legend(fontsize=8)
    title = f"Methods vs {xlabel} (error bars)"
    if other:
        title += "\nfixed: " + ", ".join(f"{XLABEL[k]} = {v:g}" for k, v in other.items())
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    out = args.out or os.path.join("outputs", "plots", DEFAULT_OUT[xcol])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved:", out)

    # print summary tables in terminal too
    pd.set_option("display.width", 200)
    print(f"\n{LABELS.get(args.metric, args.metric)} (mean across seeds):")
    print(d.pivot_table(index="method", columns=xcol, values=args.metric).round(1))
    print(f"\n{args.metric} (median across seeds):")
    print(d.pivot_table(index="method", columns=xcol, values=args.metric, aggfunc="median").round(1))


if __name__ == "__main__":
    main()