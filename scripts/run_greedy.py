import os, sys
sys.path.insert(0, "src")   # pour importer closures et config
import sumo_rl
from closures import RoadClosures, candidate_edges
from common import build_phase_lanes

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

green = 30 # durée du feu vert
yellow = 3 # durée du feu orange
seed = 0 # graine

def phase_counts(conn, lanes_per_phase):
    """Compte le nombre de véhicules par phase"""
    return [sum(conn.lane.getLastStepVehicleNumber(l) for l in lanes) # getLastStepHaltingNumber pour compter seulement les véhicules arrêtés
            for lanes in lanes_per_phase]

def choose_action(env, ts_id, conn, phase_lanes):
    """Choisit l'action"""
    counts = phase_counts(conn, phase_lanes[ts_id])
    return max(range(len(counts)), key=counts.__getitem__)

def run(green=green, seed=seed):
    env = sumo_rl.parallel_env(
            net_file=NET, route_file=ROU, use_gui=False,
            num_seconds=3600, delta_time=green + yellow, yellow_time=yellow,
            min_green=5, fixed_ts=False,
            reward_fn="diff-waiting-time",
            sumo_seed=seed,
            out_csv_name="outputs/greedy",
            additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true",
        )
    env.reset(seed=seed)
    conn = env.unwrapped.env.sumo
    closures = RoadClosures(conn, candidate_edges(NET), seed=seed)
    phase_lanes = {a: build_phase_lanes(env, a) for a in env.agents}
    step = 1

    while env.agents:
        actions = {a: choose_action(env, a, conn, phase_lanes) for a in env.agents}
        env.step(actions)
        closures.step(conn.simulation.getTime())
        step += 1

    env.reset()
    env.close()
    print("fini")

if __name__ == "__main__":
    run()