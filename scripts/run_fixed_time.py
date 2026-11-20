import os, sys
sys.path.insert(0, "src")   # pour importer closures et config
import sumo_rl
from closures import RoadClosures, candidate_edges

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

green = 30 # durée du feu vert
yellow = 3 # durée du feu orange
seed = 0 # graine

def run(green=green, seed=seed):
    env = sumo_rl.parallel_env(
            net_file=NET, route_file=ROU, use_gui=False,
            num_seconds=3600, delta_time=green + yellow, yellow_time=yellow,
            min_green=5, fixed_ts=False,
            reward_fn="diff-waiting-time",
            sumo_seed=seed,
            out_csv_name="outputs/fixed_time",
            additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true",
        )
    env.reset(seed=seed)
    conn = env.unwrapped.env.sumo          # connexion TraCI (existe après reset)
    closures = RoadClosures(conn, candidate_edges(NET), seed=seed)
    step = 1

    while env.agents:
        actions = {a: step % env.action_space(a).n for a in env.agents} # Changement de direction une fois sur 2
        env.step(actions)
        closures.step(conn.simulation.getTime())
        step += 1

    env.reset()
    env.close()
    print("fini")

if __name__ == "__main__":
    run()