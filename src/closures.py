import random
import sumolib
from config import P_CLOSE, P_FULL, DURATION, MAX_CLOSED


def candidate_edges(net_file):
    """Routes entre deux carrefours à feux (on ne ferme pas les bords)."""
    net = sumolib.net.readNet(net_file)
    return [e.getID() for e in net.getEdges()
            if e.getFromNode().getType() == "traffic_light"
            and e.getToNode().getType() == "traffic_light"]


class RoadClosures:
    def __init__(self, conn, edges, seed=0):
        self.c = conn
        self.edges = edges
        self.rng = random.Random(seed)
        self.active = {}          
        self.closed_lanes = set() # voies actuellement fermées

    def open_fraction(self, edge):
        """Part des voies ouvertes (1 = tout ouvert, 0 = route fermée)."""
        n = self.c.edge.getLaneNumber(edge)
        closed = sum(f"{edge}_{i}" in self.closed_lanes for i in range(n))
        return (n - closed) / n

    def _close(self, edge, t):
        n = self.c.edge.getLaneNumber(edge)
        if n == 1 or self.rng.random() < P_FULL:
            k = n
        else:
            k = self.rng.randint(1, n - 1)
        lanes = [f"{edge}_{i}" for i in self.rng.sample(range(n), k)]
        for l in lanes:
            self.c.lane.setDisallowed(l, ["all"])
            self.closed_lanes.add(l)
        end = t + self.rng.randint(*DURATION)
        self.active[edge] = (end, lanes)
        for v in self.c.vehicle.getIDList():
            try:
                self.c.vehicle.rerouteTraveltime(v)
            except Exception:
                pass
        print(f"[t={t:.0f}] fermeture {edge}: {k}/{n} voies jusqu'à t={end:.0f}")

    def _reopen(self, edge):
        _, lanes = self.active.pop(edge)
        for l in lanes:
            self.c.lane.setDisallowed(l, [])
            self.closed_lanes.discard(l)

    def step(self, t):
        for e, (end, _) in list(self.active.items()):
            if t >= end:
                self._reopen(e)
                print(f"[t={t:.0f}] réouverture {e}")
        if len(self.active) < MAX_CLOSED and self.rng.random() < P_CLOSE:
            free = [e for e in self.edges if e not in self.active]
            if free:
                self._close(self.rng.choice(free), t)