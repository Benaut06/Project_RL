"""Shared tabular Q-learning (one Q-table across all intersections).

Train (project root, venv active):
    python scripts/run_q_learning.py --episodes 100
    python scripts/run_q_learning.py --episodes 30 --closures 0      # without closures

Saves:
    outputs/q_training_log.csv     episode log for plotting curves
    outputs/q_ckpt/q_ep10.pkl ...  checkpoints every --ckpt-every episodes
    outputs/q_table_last.pkl       last Q-table

Then run: python scripts/select_q.py  (selects best checkpoint on val seeds
and copies it to outputs/q_table.pkl for evaluate.py).
"""
import argparse
import os
import pickle
import sys
from collections import defaultdict

sys.path.insert(0, "src")   # for closures and config
import numpy as np
import pandas as pd
import sumo_rl
from closures import RoadClosures, candidate_edges
from config import SUMO_CMD
from common import build_phase_lanes

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
Q_PATH = os.path.join("outputs", "q_table.pkl")
os.makedirs("outputs", exist_ok=True)

DELTA_TIME = 10
YELLOW = 3
MIN_GREEN = 5
NUM_SECONDS = 3600

thresholds = [2, 8, 16]   # 4 congestion bins (halting vehicles per phase)
seed = 0                 

# Do not use test (100-104) or val (200-202) seeds during training.
RESERVED_SEEDS = set(range(100, 105)) | {200, 201, 202}


def encode_state(env, ts_id, obs, conn, phase_lanes):
    """Encode state as (active_phase, congestion_bin_per_phase)."""
    ts = env.unwrapped.env.traffic_signals[ts_id]
    n = ts.num_green_phases
    phase = int(np.argmax(obs[:n]))  # current green phase
    # bin halting vehicle count per phase
    levels = tuple(
        int(np.digitize(
            sum(conn.lane.getLastStepHaltingNumber(l) for l in lanes), thresholds))
        for lanes in phase_lanes[ts_id]
    )
    return (phase,) + levels


def greedy_action(Q, x, rng):
    # random tie-break among best actions
    best = np.flatnonzero(Q[x] == Q[x].max())
    return rng.choice(best)


def make_env(seed, out_csv_name=None):
    """Create SUMO env with same settings as evaluate.py."""
    return sumo_rl.parallel_env(
        net_file=NET, route_file=ROU, use_gui=False,
        num_seconds=NUM_SECONDS, delta_time=DELTA_TIME, yellow_time=YELLOW,
        min_green=MIN_GREEN, fixed_ts=False,
        reward_fn="diff-waiting-time",
        sumo_seed=seed,
        out_csv_name=out_csv_name,
        additional_sumo_cmd=SUMO_CMD,
    )


def q_learning(env, epsilon, step_size, n_episodes, gamma=0.9, seed=seed, alpha_per_visit=True,
               train=True, use_closures=True, ckpt_every=None, ckpt_dir=None, log_path=None):
    epsilon_fn = epsilon if callable(epsilon) else (lambda k: epsilon)
    alpha_fn = step_size if callable(step_size) else (lambda k: step_size)

    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    n_actions = {env.action_space(a).n for a in env.agents}
    if len(n_actions) != 1:
        raise ValueError(f"Mismatch in action counts across TLS: {n_actions}")
    action_size = n_actions.pop()

    # shared Q-table and visit counts
    Q = defaultdict(lambda: np.zeros(action_size))
    N = defaultdict(lambda: np.zeros(action_size, dtype=int))
    returns = []
    waits = []

    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w") as f:
            f.write("episode,epsilon,G,mean_wait,mean_speed_kmh,mean_stopped,n_states\n")

    for t in range(n_episodes):
        epsilon_t = epsilon_fn(t)
        obs, _ = env.reset(seed=seed + t)
        conn = env.unwrapped.env.sumo
        closures = RoadClosures(conn, candidate_edges(NET), seed=seed + t) if use_closures else None
        phase_lanes = {a: build_phase_lanes(env, a) for a in env.agents}
        states = {a: encode_state(env, a, obs[a], conn, phase_lanes)
                  for a in env.agents}

        G = 0
        disc = 1
        while env.agents:
            agents = list(env.agents)
            actions = {}

            # shared policy
            for a in agents:
                # epsilon-greedy action selection
                r = rng.random() 
                if r < epsilon_t:
                    # random action
                    actions[a] = int(rng.integers(action_size))
                else:
                    # greedy action
                    actions[a] = int(greedy_action(Q, states[a], rng))

            obs, rewards, terms, truncations, _ = env.step(actions)
            if closures is not None:
                closures.step(conn.simulation.getTime())

            # Q-learning update per agent
            for a in agents:
                x, action, r = states[a], actions[a], rewards[a]
                next_x = encode_state(env, a, obs[a], conn, phase_lanes)
                if train:
                    n = N[x][action] if alpha_per_visit else t
                    alpha = alpha_fn(n)
                    N[x][action] += 1

                    # terminal vs non-terminal target
                    if terms[a]:
                        Q[x][action] += alpha * (r - Q[x][action])
                    else:
                        Q[x][action] += alpha * (r + gamma * Q[next_x].max() - Q[x][action])

                states[a] = next_x
                G += disc * r / len(agents)  # avg discounted return across agents
            disc *= gamma

        m = pd.DataFrame(env.unwrapped.env.metrics)
        returns.append(G)
        waits.append(m["system_mean_waiting_time"].mean())
        print(f"ep {t + 1:3d}  eps={epsilon_t:.2f}  G={G:.1f}  mean_wait={waits[-1]:.2f}s  |Q|={len(Q)}",
              flush=True)

        if log_path:   # log each episode
            with open(log_path, "a") as f:
                f.write(f"{t + 1},{epsilon_t:.4f},{G:.4f},{waits[-1]:.4f},"
                        f"{m['system_mean_speed'].mean() * 3.6:.3f},"
                        f"{m['system_total_stopped'].mean():.2f},{len(Q)}\n")
        # checkpointing
        if ckpt_every and (t + 1) % ckpt_every == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            with open(os.path.join(ckpt_dir, f"q_ep{t + 1}.pkl"), "wb") as f:
                pickle.dump(dict(Q), f)
    return Q, returns, waits


def train(n_episodes=100, seed0=seed, use_closures=True, ckpt_every=10,
          ckpt_dir=os.path.join("outputs", "q_ckpt"),
          log_path=os.path.join("outputs", "q_training_log.csv"),
          epsilon=None, step_size=None, gamma=0.9):
    """Run training and save log, checkpoints, and final Q-table."""
    clash = sorted(set(range(seed0, seed0 + n_episodes)) & RESERVED_SEEDS)
    if clash:
        print(f"! WARNING: training overlaps reserved test/val seeds: {clash}. "
              f"Use seed0=1000 (--seed0 1000) when running past 100 episodes.")
    # default schedules
    epsilon = epsilon or (lambda k: max(0.05, 0.95 ** k))
    step_size = step_size or (lambda n: max(0.05, 1 / (1 + n)))

    env = make_env(seed0)
    Q, returns, waits = q_learning(
        env, epsilon=epsilon, step_size=step_size, n_episodes=n_episodes,
        gamma=gamma, seed=seed0, use_closures=use_closures,
        ckpt_every=ckpt_every, ckpt_dir=ckpt_dir, log_path=log_path,
    )
    env.close()

    with open(os.path.join("outputs", "q_table_last.pkl"), "wb") as f:
        pickle.dump(dict(Q), f)
    print("Done. Log:", log_path, "| ckpts:", ckpt_dir, "| final table: outputs/q_table_last.pkl")
    return Q, returns, waits


def make_policy(env, conn, closures, rng, q_path=Q_PATH):
    """Greedy eval policy loaded from disk for evaluate.py."""
    with open(q_path, "rb") as f:
        raw = pickle.load(f)
    size = len(next(iter(raw.values())))
    Q = defaultdict(lambda: np.zeros(size), raw)
    phase_lanes = {a: build_phase_lanes(env, a) for a in env.agents}

    def act(obs):
        return {a: int(greedy_action(Q, encode_state(env, a, obs[a], conn, phase_lanes), rng))
                for a in env.agents}
    return act


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--closures", choices=["0", "1"], default="1")
    ap.add_argument("--seed0", type=int, default=seed)
    ap.add_argument("--ckpt-dir", default=os.path.join("outputs", "q_ckpt"))
    ap.add_argument("--log", default=os.path.join("outputs", "q_training_log.csv"))
    args = ap.parse_args()
    train(n_episodes=args.episodes, seed0=args.seed0, use_closures=(args.closures == "1"),
          ckpt_every=args.ckpt_every, ckpt_dir=args.ckpt_dir, log_path=args.log)