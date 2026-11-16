import os, sys
sys.path.insert(0, "src")
import sumo_rl
from closures import RoadClosures, candidate_edges
from graph_obs import DirectedTLSGraph

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")

if __name__ == "__main__":
    env = sumo_rl.parallel_env(
        net_file=NET, route_file=ROU, use_gui=False,
        num_seconds=1200, delta_time=10, yellow_time=3,
        min_green=10, max_green=50, reward_fn="diff-waiting-time",
                additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true --no-warnings true",
    )
    env.reset(seed=0)
    conn = env.unwrapped.env.sumo
    closures = RoadClosures(conn, candidate_edges(NET), seed=0)
    graph = DirectedTLSGraph(NET, list(env.agents), conn)
    E = len(graph.edges)
    print("noeuds :", len(env.agents), "| arêtes orientées :", E)

    last = None
    while env.agents:
        env.step({a: env.action_space(a).sample() for a in env.agents})
        closures.step(conn.simulation.getTime())
        ei, attr = graph(conn, closures.closed_lanes)
        zero = tuple((graph.edges[i], round(float(attr[i, 0]) * graph.cap_max / graph.cap_nom[i], 2))
             for i in range(E) if attr[i, 0] < graph.cap_nom[i] / graph.cap_max - 1e-6)
        if zero != last:
            print(f"t={conn.simulation.getTime():.0f} shapes {tuple(ei.shape)} {tuple(attr.shape)} | capacité 0 : {zero}")
            last = zero
    env.close()