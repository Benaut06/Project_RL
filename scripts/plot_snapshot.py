import os, sys
sys.path.insert(0, "src")
import matplotlib
matplotlib.use("Agg")            # pas de fenêtre, on enregistre des PNG
import matplotlib.pyplot as plt
import numpy as np
from env_graph import GraphTrafficEnv
from plot_map import plot_state

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
TIMES = [400, 1150, 1250]       # instants des captures (s)

if __name__ == "__main__":
    os.makedirs(os.path.join("outputs", "plots"), exist_ok=True)
    env = GraphTrafficEnv(NET, ROU, num_seconds=max(TIMES) + 20)
    env.reset()
    n = len(env.agent_ids)
    n_act = env.env.action_space(env.agent_ids[0]).n
    todo, done = list(TIMES), False
    while not done and todo:
        _, _, done, _ = env.step(np.random.randint(0, n_act, size=n))
        if not done and env.conn.simulation.getTime() >= todo[0]:
            fig, ax = plt.subplots(figsize=(9, 9))
            plot_state(env.conn, env.closures.closed_lanes, ax)
            path = os.path.join("outputs", "plots", f"state_t{todo[0]}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print("enregistré :", path)
            todo.pop(0)
    env.close()