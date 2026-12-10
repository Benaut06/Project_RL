import numpy as np
import sumolib
import torch
from capacity import nominal_cap


class DirectedTLSGraph:
    """Graphe orienté : 1 nœud = 1 carrefour, 1 arête = 1 route entre deux carrefours.
    La topologie est fixe ; seuls les attributs d'arête varient (voir __call__)."""

    def __init__(self, net_file, agent_ids):
        net = sumolib.net.readNet(net_file)
        idx = {a: i for i, a in enumerate(agent_ids)}
        src, dst = [], []
        self.edges, self.uv, self.lanes = [], [], []
        for e in net.getEdges():
            if e.getFunction() != "":            # ignore les arêtes internes
                continue
            u, v = e.getFromNode().getID(), e.getToNode().getID()
            if u in idx and v in idx:
                src.append(idx[u]); dst.append(idx[v])
                self.edges.append(e.getID()); self.uv.append((u, v))
                self.lanes.append([l.getID() for l in e.getLanes()])   # sans TraCI

        self.n_edges = len(self.edges)
        ei = torch.tensor([src, dst], dtype=torch.long)                # [2, E]
        self.edge_index = torch.cat([ei, ei.flip(0)], dim=1)           # [2, 2E], FIXE
        E = self.n_edges
        # drapeau de direction : 0 = sens réel, 1 = sens inverse
        self.dir_flag = torch.cat([torch.zeros(E, 1), torch.ones(E, 1)], 0)

        self.cap_nom = np.array([nominal_cap(u, v) for u, v in self.uv], dtype=np.float32)
        self.cap_max = float(self.cap_nom.max())

    def __call__(self, conn, closed_lanes):
        """Renvoie (edge_index [2, 2E], edge_attr [2E, 6]).
        Colonnes de edge_attr :
          0 cap/cap_max  capacité ouverte (0 si tout fermé)
          1 fill         véhicules arrêtés / capacité ouverte
          2 free         place libre / cap_max
          3 occ          véhicules (tous) / capacité nominale
          4 open_frac    part des voies ouvertes
          5 direction    0 = sens réel, 1 = sens inverse
        """
        closed = set(closed_lanes)
        open_frac = np.array([sum(l not in closed for l in ls) / len(ls)
                              for ls in self.lanes], dtype=np.float32)
        halt = np.array([sum(conn.lane.getLastStepHaltingNumber(l) for l in ls)
                         for ls in self.lanes], dtype=np.float32)
        veh = np.array([sum(conn.lane.getLastStepVehicleNumber(l) for l in ls)
                        for ls in self.lanes], dtype=np.float32)

        cap = self.cap_nom * open_frac
        fill = np.where(cap > 0, np.minimum(1.0, halt / np.maximum(cap, 1e-6)), 0.0)
        free = np.maximum(0.0, cap - halt) / self.cap_max
        occ = np.minimum(1.0, veh / self.cap_nom)       # dénominateur nominal : jamais 0

        attr = np.stack([cap / self.cap_max, fill, free, occ, open_frac],
                        axis=1).astype(np.float32)
        attr = torch.from_numpy(attr)                                   # [E, 5]
        attr = torch.cat([attr, attr], 0)                               # [2E, 5]
        attr = torch.cat([attr, self.dir_flag], 1)                      # [2E, 6]
        return self.edge_index, attr