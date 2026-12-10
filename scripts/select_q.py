import glob
import os
import re
import shutil
import sys

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import evaluate as ev

CKPT_DIR = os.path.join("outputs", "q_ckpt")
OUT = os.path.join("outputs", "q_select")
VAL_SEEDS = (200, 201, 202)      # val seeds (separate from train 0-99 and test 100-104)
TOLERANCE_PTS = 1.0              # tolerance window below max completion_%


def ep_of(path):
    # parse episode index from filename
    return int(re.search(r"q_ep(\d+)", path).group(1))


def main():
    files = sorted(glob.glob(os.path.join(CKPT_DIR, "q_ep*.pkl")), key=ep_of)
    if not files:
        sys.exit(f"No checkpoints in {CKPT_DIR}: run run_q_learning.train() first.")
    os.makedirs(OUT, exist_ok=True)
    n_total = open(ev.ROU).read().count("<vehicle ")
    print(f"{len(files)} checkpoints, {len(VAL_SEEDS)} val seeds, {n_total} vehicles in route file")

    # eval each checkpoint on val seeds
    rows = []
    for path in files:
        ep = ep_of(path)
        ev.METHODS["q_ckpt"] = ("run_q_learning", {"q_path": path})
        for seed in VAL_SEEDS:
            r = ev.run_episode("q_ckpt", seed, True, ev.NUM_SECONDS, OUT)
            rows.append({"episode": ep, "seed": seed, "arrived": r["arrived"],
                         "time_loss": r["time_loss"], "trip_duration": r["trip_duration"]})
            print(f"  ep {ep:3d} seed {seed}: arrived={r['arrived']}  time_loss={r['time_loss']:.1f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "validation.csv"), index=False)

    # group by episode
    df = pd.DataFrame(rows)
    g = df.groupby("episode").agg(arrived=("arrived", "mean"), time_loss=("time_loss", "mean"),
                                  trip_duration=("trip_duration", "mean"))
    g["completion_%"] = g["arrived"] / n_total * 100
    pd.set_option("display.width", 200)
    print("\n=== Validation (mean across seeds) ===")
    print(g.round(2).to_string())

    # min time_loss among top-completion checkpoints
    best_completion = g["completion_%"].max()
    candidates = g[g["completion_%"] >= best_completion - TOLERANCE_PTS]
    best_ep = int(candidates["time_loss"].idxmin())
    print(f"\nBest checkpoint: episode {best_ep} "
          f"(completion {g.loc[best_ep, 'completion_%']:.1f}%, delay {g.loc[best_ep, 'time_loss']:.1f}s)")
    shutil.copy(os.path.join(CKPT_DIR, f"q_ep{best_ep}.pkl"), os.path.join("outputs", "q_table.pkl"))
    print("Copied to outputs/q_table.pkl (loaded by evaluate.py).")


if __name__ == "__main__":
    main()