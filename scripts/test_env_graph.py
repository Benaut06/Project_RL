import os, sys
sys.path.insert(0, "src")
import numpy as np
from env_graph import GraphTrafficEnv

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")

if __name__ == "__main__":
    env = GraphTrafficEnv(NET, ROU, num_seconds=600)
    s = env.reset()
    print("x", s["x"].shape, "| edge_index", tuple(s["edge_index"].shape),
          "| edge_attr", tuple(s["edge_attr"].shape))
    n = len(env.agent_ids)
    n_act = env.env.action_space(env.agent_ids[0]).n
    done, steps = False, 0
    while not done:
        s, r, done, _ = env.step(np.random.randint(0, n_act, size=n))
        steps += 1
        if s is not None and steps % 10 == 0:
            print(steps, s["x"].shape, s["edge_attr"].shape, "récompense moy.", r.mean())
    env.close()
    print("fini")