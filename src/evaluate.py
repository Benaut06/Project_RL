"""Shared evaluation script: no policy logic lives here.
Each method defines make_policy(env, conn, closures, rng, **params) -> act(obs)
in its own script (scripts/run_*.py). evaluate.py just runs them on the same
seeds and SUMO settings, then logs the metrics.

Usage (from project root, env active):
    python src/evaluate.py --methods fixed_k3 --seeds 100 --closures 0 --num-seconds 600      # quick check
    python src/evaluate.py                                                                   # all methods, with/without closures

Disruption sweeps (each flag overrides config.py for that episode):
    --p-close 0 0.05 0.1 0.15       closure probability per decision step (0 = no closures)
    --p-full 0.25 0.5 0.75 0.9      share of FULL closures (rest are partial lane closures)
    --max-closed 1 2 3              max number of simultaneously closed roads
    --default-cap 15 30 45          DEFAULT_CAP in capacity.py (virtual road capacity, in vehicles)
Multiple flags are combined via cartesian product. Omitted flags keep config.py / capacity.py values.
Without --p-close, sweeps use P_CLOSE from config.py; to sweep with no closures use --p-close 0.
NOTE: capacity only appears in our observations (graph, road occupancy); SUMO doesn't enforce it.
Only methods whose inputs read capacity.py (like DQN-GNN if its graph uses it) react to --default-cap;
heuristics and Q-learning will give the exact same numbers.
Examples:
    python src/evaluate.py --p-close 0.1 --p-full 0 0.5 1 --out outputs/eval_pfull
    python src/evaluate.py --p-close 0.2 --max-closed 1 2 3 --out outputs/eval_maxclosed
    python src/evaluate.py --methods dqn greedy_all --p-close 0.1 --default-cap 15 30 45 --out outputs/eval_cap

Outputs: <out>/runs.csv, summary.csv, tripinfo/
Methods with missing scripts or checkpoint files are skipped with a message.
"""
import argparse
import importlib
import itertools
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import sumo_rl
import closures as closures_mod
from closures import RoadClosures, candidate_edges
from config import SUMO_CMD
try:
    import capacity as capacity_mod          # src/capacity.py: DEFAULT_CAP, CAP, nominal_cap()
except ImportError:
    capacity_mod = None

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
Q_PATH = os.path.join("outputs", "q_table.pkl")
Q_AWARE_PATH = os.path.join("outputs", "q_table_aware.pkl")
DQN_PATH = os.path.join("outputs", "dqn_best_ep69.pt")      # update as needed (see run_dqn.py)

# Same env settings for ALL methods (and for training learned policies).
DELTA_TIME = 10
YELLOW = 3
MIN_GREEN = 5
NUM_SECONDS = 3600
TEST_SEEDS = (100, 101, 102, 103, 104)

# config.py defaults: used whenever a sweep flag is not passed
P_CLOSE_DEFAULT = closures_mod.P_CLOSE
P_FULL_DEFAULT = closures_mod.P_FULL
MAX_CLOSED_DEFAULT = closures_mod.MAX_CLOSED
DEFAULT_CAP_DEFAULT = capacity_mod.DEFAULT_CAP if capacity_mod is not None else float("nan")

# label -> (module in scripts/, kwargs forwarded to make_policy)
# fixed_kN: switch phase every N steps (green ≈ N * DELTA_TIME - YELLOW s)
# Params ending in "_path" are checked on disk before running.
METHODS = {
    "random": ("run_random", {}),
    "fixed_k1": ("run_fixed_time", {"green_steps": 1}),
    "fixed_k2": ("run_fixed_time", {"green_steps": 2}),
    "fixed_k3": ("run_fixed_time", {"green_steps": 3}),
    "fixed_k5": ("run_fixed_time", {"green_steps": 5}),
    "greedy_all": ("run_greedy", {"count": "all"}),
    "greedy_halt": ("run_greedy", {"count": "halting"}),
    "maxpressure": ("run_max_pressure", {"closure_aware": False}),
    "maxpressure_closure": ("run_max_pressure", {"closure_aware": True}),
    "q_learning": ("run_q_learning", {"q_path": Q_PATH}),
    "q_aware": ("run_q_learning", {"q_path": Q_AWARE_PATH}),
    "dqn": ("run_dqn", {"model_path": DQN_PATH}),
}


def unavailable_reason(label):
    # check script and any *_path files exist
    module, params = METHODS[label]
    if not any(os.path.exists(os.path.join(d, module + ".py")) for d in ("scripts", "src")):
        return f"{module}.py not found"
    for k, v in params.items():
        if k.endswith("_path") and not os.path.exists(v):
            return f"{v} not found"
    return None


def make_policy(label, env, conn, closures, rng):
    module, params = METHODS[label]
    return importlib.import_module(module).make_policy(env, conn, closures, rng, **params)


def parse_tripinfo(path):
    for _ in range(5):                                  # SUMO can take a moment to flush/release the file
        if os.path.exists(path) and os.path.getsize(path) > 0:
            break
        time.sleep(0.5)
    try:
        trips = ET.parse(path).getroot().findall("tripinfo")
    except Exception as e:
        print(f"  ! could not read tripinfo ({path}): {e}")
        return {"arrived": np.nan, "trip_duration": np.nan, "trip_wait": np.nan, "time_loss": np.nan}
    g = lambda k: float(np.mean([float(t.get(k)) for t in trips])) if trips else np.nan
    return {"arrived": len(trips), "trip_duration": g("duration"),
            "trip_wait": g("waitingTime"), "time_loss": g("timeLoss")}


def col_mean(m, name):
    return float(m[name].mean()) if name in m.columns else np.nan


def build_settings(closures_mode, p_close, p_full, max_closed, default_cap=None):
    """List of (use_closures, p_close, p_full, max_closed, default_cap), deduplicated.

    Without sweep flags: off/on closure modes using config.py defaults.
    With sweep flags: cartesian product of given lists; p_close = 0 gives a no-closure run
    (p_full / max_closed don't apply, but default_cap is kept)."""
    if not (p_close or p_full or max_closed or default_cap):
        modes = {"0": [False], "1": [True], "both": [False, True]}[closures_mode]
        return [(m, None, None, None, None) for m in modes]
    out = []
    for p, f, m, c in itertools.product(p_close or [None], p_full or [None],
                                        max_closed or [None], default_cap or [None]):
        if p is not None and p <= 0:
            out.append((False, 0.0, None, None, c))
        else:
            out.append((True, p, f, m, c))
    return list(dict.fromkeys(out))


def run_episode(label, seed, use_closures, num_seconds, out_dir,
                p_close=None, p_full=None, max_closed=None, default_cap=None):
    """p_close / p_full / max_closed / default_cap = None: use config.py / capacity.py default.
    Otherwise override for this episode, then restore."""
    t0 = time.time()
    if use_closures:
        p_eff = P_CLOSE_DEFAULT if p_close is None else p_close
        pf_eff = P_FULL_DEFAULT if p_full is None else p_full
        mc_eff = MAX_CLOSED_DEFAULT if max_closed is None else int(max_closed)
        tag = f"p{p_eff:g}_f{pf_eff:g}_m{mc_eff}"
    else:
        p_eff, pf_eff, mc_eff = 0.0, np.nan, np.nan
        tag = "noclosure"
    cap_eff = DEFAULT_CAP_DEFAULT if default_cap is None else float(default_cap)
    tag += f"_cap{cap_eff:g}"
    if default_cap is not None and capacity_mod is None:
        raise RuntimeError("src/capacity.py not found: cannot change DEFAULT_CAP")
    tripfile = os.path.join(out_dir, "tripinfo", f"{label}_{tag}_s{seed}.xml")
    os.makedirs(os.path.dirname(tripfile), exist_ok=True)

    try:
        if use_closures:
            # closures.py reads these globals each step / when opening closures
            closures_mod.P_CLOSE, closures_mod.P_FULL, closures_mod.MAX_CLOSED = p_eff, pf_eff, mc_eff
        if default_cap is not None:
            capacity_mod.DEFAULT_CAP = cap_eff   # read by nominal_cap() when building graph
        env = sumo_rl.parallel_env(
            net_file=NET, route_file=ROU, use_gui=False,
            num_seconds=num_seconds, delta_time=DELTA_TIME, yellow_time=YELLOW,
            min_green=MIN_GREEN, fixed_ts=False, reward_fn="diff-waiting-time",
            sumo_seed=seed,
            additional_sumo_cmd=f"{SUMO_CMD} --tripinfo-output {tripfile}",
        )
        obs, _ = env.reset(seed=seed)
        conn = env.unwrapped.env.sumo
        # Same seed + params => same closure schedule across methods.
        closures = RoadClosures(conn, candidate_edges(NET), seed=seed) if use_closures else None
        rng = np.random.default_rng(seed)
        act = make_policy(label, env, conn, closures, rng)

        n_veh, n_closed, ret = [], [], 0.0
        while env.agents:
            obs, rew, _, _, _ = env.step(act(obs))
            if closures is not None:
                closures.step(conn.simulation.getTime())
                n_closed.append(len(closures.active))
            n_veh.append(conn.vehicle.getIDCount())
            ret += float(np.mean(list(rew.values()))) if rew else 0.0
        m = pd.DataFrame(env.unwrapped.env.metrics)
        env.close()                                     # skip final reset so tripinfo isn't overwritten
    finally:                                            # restore defaults even if the run crashes
        closures_mod.P_CLOSE = P_CLOSE_DEFAULT
        closures_mod.P_FULL = P_FULL_DEFAULT
        closures_mod.MAX_CLOSED = MAX_CLOSED_DEFAULT
        if capacity_mod is not None:
            capacity_mod.DEFAULT_CAP = DEFAULT_CAP_DEFAULT

    row = {
        "method": label, "closures": int(use_closures),
        "p_close": p_eff, "p_full": pf_eff, "max_closed": mc_eff, "default_cap": cap_eff, "seed": seed,
        "return": ret,
        "mean_waiting_time": col_mean(m, "system_mean_waiting_time"),
        "mean_speed_kmh": col_mean(m, "system_mean_speed") * 3.6,
        "mean_stopped": col_mean(m, "system_total_stopped"),
        "mean_vehicles": float(np.mean(n_veh)) if n_veh else np.nan,
        "unfinished": n_veh[-1] if n_veh else np.nan,
        "closed_edges_mean": float(np.mean(n_closed)) if n_closed else 0.0,
        "wall_s": round(time.time() - t0, 1),
    }
    row.update(parse_tripinfo(tripfile))
    return row


METRICS = ["mean_waiting_time", "mean_speed_kmh", "mean_stopped", "mean_vehicles",
           "trip_duration", "trip_wait", "time_loss", "arrived", "unfinished",
           "closed_edges_mean", "return"]
KEYS = ["method", "closures", "p_close", "p_full", "max_closed", "default_cap"]


def summarize(df):
    g = df.groupby(KEYS, dropna=False)[METRICS]       # dropna=False keeps no-closure rows (p_full is NaN)
    mean, std = g.mean(), g.std().fillna(0.0)
    out = mean.round(2).astype(str) + " ± " + std.round(2).astype(str)
    out.insert(0, "n_seeds", df.groupby(KEYS, dropna=False).size())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(TEST_SEEDS))
    ap.add_argument("--closures", choices=["0", "1", "both"], default="both",
                    help="only used when no sweep flag is passed")
    ap.add_argument("--p-close", nargs="+", type=float, default=None,
                    help="sweep P_CLOSE (0 = no closures)")
    ap.add_argument("--p-full", nargs="+", type=float, default=None,
                    help="sweep P_FULL (fraction of full closures, in [0, 1])")
    ap.add_argument("--max-closed", nargs="+", type=int, default=None,
                    help="sweep MAX_CLOSED (max simultaneously closed roads)")
    ap.add_argument("--default-cap", nargs="+", type=float, default=None,
                    help="sweep DEFAULT_CAP (default virtual road capacity, in vehicles)")
    ap.add_argument("--num-seconds", type=int, default=NUM_SECONDS)
    ap.add_argument("--out", default=os.path.join("outputs", "eval"))
    args = ap.parse_args()

    # basic range checks on sweep args
    for v in args.p_full or []:
        if not 0 <= v <= 1:
            sys.exit(f"--p-full must be between 0 and 1 (got {v})")
    for v in args.max_closed or []:
        if v < 1:
            sys.exit(f"--max-closed must be >= 1 (got {v}); for no closures use --p-close 0")

    for v in args.default_cap or []:
        if v <= 0:
            sys.exit(f"--default-cap must be > 0 (got {v})")
    if args.default_cap and capacity_mod is None:
        sys.exit("src/capacity.py not found: cannot sweep DEFAULT_CAP.")

    os.makedirs(args.out, exist_ok=True)
    # filter out missing scripts/checkpoints
    methods = []
    for m in args.methods:
        if m not in METHODS:
            print(f"! skipping unknown method: {m}")
            continue
        why = unavailable_reason(m)
        if why:
            print(f"! skipping {m}: {why}")
            continue
        methods.append(m)

    settings = build_settings(args.closures, args.p_close, args.p_full, args.max_closed, args.default_cap)
    print("config.py defaults used when flag omitted: "
          f"P_CLOSE={P_CLOSE_DEFAULT}, P_FULL={P_FULL_DEFAULT}, MAX_CLOSED={MAX_CLOSED_DEFAULT}, "
          f"DEFAULT_CAP={DEFAULT_CAP_DEFAULT:g}")

    rows = []
    total = len(methods) * len(settings) * len(args.seeds)
    print(f"{total} episodes to run ({len(methods)} methods x {len(settings)} settings x {len(args.seeds)} seeds)")
    for label in methods:
        for use_cl, p, f, mc, cap in settings:
            for seed in args.seeds:
                tag = ("no closures" if not use_cl else
                       f"P_CLOSE={P_CLOSE_DEFAULT if p is None else p:g} "
                       f"P_FULL={P_FULL_DEFAULT if f is None else f:g} "
                       f"MAX_CLOSED={MAX_CLOSED_DEFAULT if mc is None else mc}")
                tag += f" DEFAULT_CAP={DEFAULT_CAP_DEFAULT if cap is None else cap:g}"
                print(f"[{len(rows) + 1}/{total}] {label} | {tag} | seed={seed}", flush=True)
                rows.append(run_episode(label, seed, use_cl, args.num_seconds, args.out,
                                        p_close=p, p_full=f, max_closed=mc, default_cap=cap))
                # save incrementally in case a long sweep gets interrupted
                pd.DataFrame(rows).to_csv(os.path.join(args.out, "runs.csv"), index=False)

    if not rows:
        sys.exit("No episodes ran.")
    pretty = summarize(pd.DataFrame(rows))
    pretty.to_csv(os.path.join(args.out, "summary.csv"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== Summary (mean ± std across seeds) ===")
    print(pretty.to_string())


if __name__ == "__main__":
    main()