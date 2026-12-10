import numpy as np
import sumo_rl
from closures import RoadClosures, candidate_edges
from graph_obs import DirectedTLSGraph


class GraphTrafficEnv:
    def __init__(self, net_file, route_file, num_seconds=3600, delta_time=10,
                 yellow_time=3, min_green=10, max_green=50,
                 closures=True, seed=1, **kw):
        self.net_file = net_file
        self.use_closures = closures
        self.seed = seed
        self.env = sumo_rl.parallel_env(
            net_file=net_file, route_file=route_file, use_gui=False,
            num_seconds=num_seconds, delta_time=delta_time, yellow_time=yellow_time,
            min_green=min_green, max_green=max_green, reward_fn="diff-waiting-time",
            additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true --no-warnings true", **kw)
        self.agent_ids = None
        self.graph = None            # construit au premier reset, puis conservé
        self.candidates = candidate_edges(net_file)   # idem : calculé une fois

    def _pack(self, obs, rew=None):
        x = np.stack([obs[a] for a in self.agent_ids]).astype(np.float32)
        ei, attr = self.graph(self.conn, self.closures.closed_lanes)
        out = {"x": x, "edge_index": ei, "edge_attr": attr}
        if rew is not None:
            r = np.array([rew[a] for a in self.agent_ids], dtype=np.float32)
            return out, r
        return out

    def reset(self, seed=None):
        seed = self.seed if seed is None else seed
        obs, _ = self.env.reset(seed=seed)
        self.conn = self.env.unwrapped.env.sumo          # nouvelle connexion à chaque reset
        if self.agent_ids is None:
            self.agent_ids = list(self.env.agents)       # ordre fixé une fois
        if self.graph is None:
            self.graph = DirectedTLSGraph(self.net_file, self.agent_ids)
        self.closures = RoadClosures(self.conn, self.candidates, seed=seed)
        return self._pack(obs)

    def step(self, actions):
        """actions : vecteur de N entiers, dans l'ordre de self.agent_ids.
        Renvoie (état suivant, récompenses [N], done, info).
        done=True signifie fin de l'épisode par troncature : l'état suivant est
        valide et doit servir à bootstrapper."""
        acts = {a: int(actions[i]) for i, a in enumerate(self.agent_ids)}
        obs, rew, term, trunc, info = self.env.step(acts)
        if self.use_closures:
            self.closures.step(self.conn.simulation.getTime())
        done = len(self.env.agents) == 0
        out, r = self._pack(obs, rew)            # toujours, même au dernier pas
        return out, r, done, info

    def close(self):
        self.env.close()