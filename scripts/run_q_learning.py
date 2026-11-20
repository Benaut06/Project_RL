import os, sys
sys.path.insert(0, "src")   # pour importer closures et config
import sumo_rl
from closures import RoadClosures, candidate_edges
import numpy as np
import pandas as pd
from collections import defaultdict
import pickle
from common import build_phase_lanes

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

thresholds = [2, 8, 16] # 4 niveau en fonction du nombre de véhicules arrêtés (à ajuster)

yellow = 3 # durée du feu orange
seeds = (100, 101, 102, 103, 104) # graines
n_episodes = 3
seed = 0

def encode_state(env, ts_id, obs, conn, phase_lanes):
    """Encodage des états : (phase active, niveau de congestion de chaque phase)"""
    ts = env.unwrapped.env.traffic_signals[ts_id]
    n = ts.num_green_phases
    phase = int(np.argmax(obs[:n])) # phase verte active
    # somme des véhicules arrêtés sur les voies de chaque phase, convertie en niveau
    levels = tuple(
        int(np.digitize(
            sum(conn.lane.getLastStepHaltingNumber(l) for l in lanes), thresholds))
        for lanes in phase_lanes[ts_id]
    )
    return (phase,) + levels

def greedy_action(Q, x, rng):
    best = np.flatnonzero(Q[x] == Q[x].max())
    return rng.choice(best)

def q_learning(env, epsilon, step_size, n_episodes, gamma=0.9, seed=seed, alpha_per_visit=True, train=True):
    epsilon_fn = epsilon if callable(epsilon) else (lambda k: epsilon)
    alpha_fn = step_size if callable(step_size) else (lambda k: step_size)

    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    n_actions = {env.action_space(a).n for a in env.agents}
    action_size = n_actions.pop()

    Q = defaultdict(lambda: np.zeros(action_size))
    N = defaultdict(lambda: np.zeros(action_size, dtype=int))
    returns = []
    waits = []

    for t in range(n_episodes):
        epsilon_t = epsilon_fn(t)
        obs, _ = env.reset(seed=seed + t)
        conn = env.unwrapped.env.sumo
        closures = RoadClosures(conn, candidate_edges(NET), seed=seed + t)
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
                # Behaviour policy (ε-Greedy policy)
                r = rng.random() # floating-point number between 0 and 1 
                if r < epsilon_t:
                    # Uniform action
                    actions[a] = int(rng.integers(action_size))
                else:
                    # Greedy policy
                    actions[a] = int(greedy_action(Q, states[a], rng))

            obs, rewards, terms, truncations, _ = env.step(actions)
            closures.step(conn.simulation.getTime())

            for a in agents:
                x, action, r = states[a], actions[a], rewards[a]
                next_x = encode_state(env, a, obs[a], conn, phase_lanes)
                if train:
                    n = N[x][action] if alpha_per_visit else t
                    alpha = alpha_fn(n)
                    N[x][action] += 1

                    if terms[a]:
                        Q[x][action] += alpha * (r - Q[x][action])
                    else:
                        Q[x][action] += alpha * (r + gamma * Q[next_x].max() - Q[x][action])

                states[a] = next_x
                G += disc * r / len(agents) # return mean per agent
            disc *= gamma

        m = pd.DataFrame(env.unwrapped.env.metrics)
        returns.append(G)
        waits.append(m["system_mean_waiting_time"].mean())
        print(f"ép. {t:3d}  eps={epsilon_t:.2f}  G={G:.1f}  attente moy={waits[-1]:.2f}s  |Q|={len(Q)}")
    return Q, returns, waits

def make_env(seed, out_csv_name=None):
    """Construit l'environnement Sumo"""
    return sumo_rl.parallel_env(
        net_file=NET, route_file=ROU, use_gui=False,
        num_seconds=3600, delta_time=10, yellow_time=yellow,
        min_green=5, fixed_ts=False,
        reward_fn="diff-waiting-time",
        sumo_seed=seed,
        out_csv_name=out_csv_name,
        additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true",
    )


def evaluate(Q, seed):
    """Politique greedy apprise, appliquée à tous les carrefours, sans apprentissage."""
    env = make_env(seed, out_csv_name=f"outputs/q_eval_s{seed}")
    obs, _ = env.reset(seed=seed)
    conn = env.unwrapped.env.sumo
    closures = RoadClosures(conn, candidate_edges(NET), seed=seed)
    phase_lanes = {a: build_phase_lanes(env, a) for a in env.agents}
    rng = np.random.default_rng(seed)

    while env.agents:
        actions = {}
        for a in env.agents:
            x = encode_state(env, a, obs[a], conn, phase_lanes)
            actions[a] = int(greedy_action(Q, x, rng))
        obs, _, _, _, _ = env.step(actions)
        closures.step(conn.simulation.getTime())

    m = pd.DataFrame(env.unwrapped.env.metrics)
    result = {
        "method": "q_learning", "seed": seed,
        "mean_waiting_time": m["system_mean_waiting_time"].mean(),
        "mean_speed": m["system_mean_speed"].mean(),
        "mean_stopped": m["system_total_stopped"].mean(),
    }
    env.reset()
    env.close()
    return result

def run(n_episodes=n_episodes, eval_seeds=seeds):
    # 1) Entraînement
    env = make_env(seed, out_csv_name=None)
    Q, returns, waits = q_learning(
        env,
        epsilon=lambda k: max(0.01, 1/(k+1)),
        step_size=lambda n: 1 / (1 + n),
        n_episodes=n_episodes,
        gamma=0.9,
        seed=seed,
    )
    env.close()

    # 2) Sauvegarde
    with open("outputs/q_table.pkl", "wb") as f:
        pickle.dump(dict(Q), f)
    pd.DataFrame({"return": returns, "mean_wait": waits}).to_csv(
        "outputs/q_training_curve.csv", index_label="episode")

    # 3) Évaluation sur des graines jamais vues à l'entraînement
    Qd = defaultdict(lambda: np.zeros(len(next(iter(Q.values())))), Q)
    rows = [evaluate(Qd, s) for s in eval_seeds]
    df = pd.DataFrame(rows)
    df.to_csv("outputs/q_eval.csv", index=False)
    print(df[["mean_waiting_time", "mean_speed", "mean_stopped"]].agg(["mean", "std"]))

if __name__ == "__main__":
    run()