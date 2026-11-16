import os
import numpy as np
import sumo_rl
from closures import RoadClosures, candidate_edges
from graph_obs import DirectedTLSGraph


class GraphTrafficEnv:
    def __init__(self, net_file, route_file, num_seconds=3600, delta_time=10,
                 closures=True, seed=0, drop_closed=False, **kw):
        self.net_file = net_file
        self.use_closures = closures
        self.seed = seed
        self.env = sumo_rl.parallel_env(
            net_file=net_file, route_file=route_file, use_gui=False,
            num_seconds=num_seconds, delta_time=delta_time, yellow_time=3,
            min_green=10, max_green=50, reward_fn="diff-waiting-time",
            additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true --no-warnings true", **kw)
        self.drop_closed = drop_closed
        self.agent_ids = None

    def _pack(self, obs, rew=None):
        x = np.stack([obs[a] for a in self.agent_ids]).astype(np.float32)
        ei, attr = self.graph(self.conn, self.closures.closed_lanes)
        out = {"x": x, "edge_index": ei, "edge_attr": attr}
        if rew is not None:
            r = np.array([rew[a] for a in self.agent_ids], dtype=np.float32)
            return out, r
        return out

    def reset(self, seed=None):
        obs, _ = self.env.reset(seed=self.seed if seed is None else seed)
        self.agent_ids = list(self.env.agents)
        self.conn = self.env.unwrapped.env.sumo
        self.closures = RoadClosures(self.conn, candidate_edges(self.net_file),
                                     seed=self.seed if seed is None else seed)
        self.graph = DirectedTLSGraph(self.net_file, self.agent_ids, self.conn,
                                      drop_closed=self.drop_closed)
        return self._pack(obs)

    def step(self, actions):
        """actions : vecteur de N entiers, dans l'ordre de self.agent_ids."""
        acts = {a: int(actions[i]) for i, a in enumerate(self.agent_ids)}
        obs, rew, term, trunc, info = self.env.step(acts)
        if self.use_closures:
            self.closures.step(self.conn.simulation.getTime())
        done = len(self.env.agents) == 0
        if done:   # à la fin, sumo_rl vide self.env.agents : on garde les derniers obs
            return None, np.zeros(len(self.agent_ids), np.float32), True, info
        out, r = self._pack(obs, rew)
        return out, r, False, info

    def close(self):
        self.env.close()