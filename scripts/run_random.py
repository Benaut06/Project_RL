import os, sys
sys.path.insert(0, "src")   # pour importer closures et config
import sumo_rl
from closures import RoadClosures, candidate_edges

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

def make_policy(env, conn, closures, rng):
    return lambda obs: {a: int(rng.integers(env.action_space(a).n)) for a in env.agents}

if __name__ == "__main__":
    env = sumo_rl.parallel_env(
        net_file=NET, route_file=ROU, use_gui=False,
        num_seconds=3600, delta_time=10, yellow_time=3,
        min_green=10, max_green=50,
        reward_fn="diff-waiting-time",
        out_csv_name="outputs/random_closures",
        additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true",
    )
    env.reset(seed=0)
    conn = env.unwrapped.env.sumo          # connexion TraCI (existe après reset)
    closures = RoadClosures(conn, candidate_edges(NET), seed=0)

    while env.agents:
        actions = {a: env.action_space(a).sample() for a in env.agents}
        env.step(actions)
        closures.step(conn.simulation.getTime())

    env.reset()
    env.close()
    print("fini")