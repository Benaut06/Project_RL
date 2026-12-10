"""Run a method in sumo-gui with evaluate.py settings.

Examples (project root, venv active):
    python scripts/watch.py --method greedy_all --closures 1
    python scripts/watch.py --method maxpressure --seed 100 --num-seconds 900 --delay 150
"""
import argparse
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import numpy as np
import sumo_rl
from closures import RoadClosures, candidate_edges
from config import SUMO_CMD
import evaluate as ev   # reuse METHODS, make_policy, and config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="greedy_all", choices=list(ev.METHODS))
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--closures", choices=["0", "1"], default="1")
    ap.add_argument("--num-seconds", type=int, default=600)
    ap.add_argument("--delay", type=int, default=100, help="delay between steps (ms)")
    args = ap.parse_args()

    # start GUI env
    env = sumo_rl.parallel_env(
        net_file=ev.NET, route_file=ev.ROU, use_gui=True,
        num_seconds=args.num_seconds, delta_time=ev.DELTA_TIME, yellow_time=ev.YELLOW,
        min_green=ev.MIN_GREEN, fixed_ts=False, reward_fn="diff-waiting-time",
        sumo_seed=args.seed,
        additional_sumo_cmd=f"{SUMO_CMD} --delay {args.delay}",
    )
    obs, _ = env.reset(seed=args.seed)
    conn = env.unwrapped.env.sumo
    closures = (RoadClosures(conn, candidate_edges(ev.NET), seed=args.seed)
                if args.closures == "1" else None)
    act = ev.make_policy(args.method, env, conn, closures, np.random.default_rng(args.seed))

    # step until done
    while env.agents:
        obs, *_ = env.step(act(obs))
        if closures is not None:
            closures.step(conn.simulation.getTime())
    env.close()
    print("done")


if __name__ == "__main__":
    main()