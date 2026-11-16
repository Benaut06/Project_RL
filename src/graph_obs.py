import numpy as np
import sumolib
import torch
from capacity import nominal_cap


class DirectedTLSGraph:
    """Graphe orienté : 1 nœud = 1 carrefour, 1 arête = 1 route entre deux carrefours."""

    def __init__(self, net_file, agent_ids, conn, drop_closed=False):
        net = sumolib.net.readNet(net_file)
        idx = {a: i for i, a in enumerate(agent_ids)}
        src, dst, self.edges, self.uv = [], [], [], []
        for e in net.getEdges():
            u, v = e.getFromNode().getID(), e.getToNode().getID()
            if u in idx and v in idx:
                src.append(idx[u]); dst.append(idx[v])
                self.edges.append(e.getID()); self.uv.append((u, v))
        self.edge_index = torch.tensor([src, dst], dtype=torch.long)   # [2, E]
        self.lanes = [[f"{e}_{i}" for i in range(conn.edge.getLaneNumber(e))]
                      for e in self.edges]
        self.cap_nom = np.array([nominal_cap(u, v) for u, v in self.uv], dtype=np.float32)
        self.cap_max = float(self.cap_nom.max())
        self.drop_closed = drop_closed

    def __call__(self, conn, closed_lanes):
        open_frac = np.array([sum(l not in closed_lanes for l in ls) / len(ls)
                              for ls in self.lanes], dtype=np.float32)
        halt = np.array([sum(conn.lane.getLastStepHaltingNumber(l) for l in ls)
                         for ls in self.lanes], dtype=np.float32)

        cap = self.cap_nom * open_frac                       # 0 si route fermée
        fill = np.where(cap > 0, np.minimum(1.0, halt / np.maximum(cap, 1e-6)), 0.0)
        free = np.maximum(0.0, cap - halt) / self.cap_max
        attr = np.stack([cap / self.cap_max, fill, free], axis=1).astype(np.float32)
        attr = torch.tensor(attr)                           

        # arêtes dans les deux sens + flag de direction (0 = entrante, 1 = sortante)
        n = attr.shape[0]
        ei = torch.cat([self.edge_index, self.edge_index.flip(0)], dim=1)
        attr = torch.cat([torch.cat([attr, torch.zeros(n, 1)], 1),
                          torch.cat([attr, torch.ones(n, 1)], 1)], 0)   
        if self.drop_closed:
            keep = attr[:, 0] > 0
            ei, attr = ei[:, keep], attr[keep]
        return ei, attr