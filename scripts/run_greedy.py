import os, sys
sys.path.insert(0, "src")   # for closures and config
import sumo_rl
from closures import RoadClosures, candidate_edges
from common import build_phase_lanes

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

green = 30 # green duration
yellow = 3 # yellow duration
seed = 0 # seed

def phase_counts(conn, lanes_per_phase, halting=False):
    """Vehicle count per phase (halting=True: stopped vehicles only)."""
    fn = conn.lane.getLastStepHaltingNumber if halting else conn.lane.getLastStepVehicleNumber
    return [sum(fn(l) for l in lanes) for lanes in lanes_per_phase]

def choose_action(env, ts_id, conn, phase_lanes, halting=False):
    """Pick phase with highest count."""
    counts = phase_counts(conn, phase_lanes[ts_id], halting)
    # argmax phase
    return max(range(len(counts)), key=counts.__getitem__)

def make_policy(env, conn, closures, rng, count="all"):
    """count: "all" (all vehicles) or "halting" (halting only)."""
    phase_lanes = {a: build_phase_lanes(env, a) for a in env.agents}
    halting = (count == "halting")
    return lambda obs: {a: choose_action(env, a, conn, phase_lanes, halting) for a in env.agents}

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
    act = make_policy(env, conn, closures, None)

    # sim loop + road closures
    while env.agents:
        env.step(act(None))
        closures.step(conn.simulation.getTime())

    env.reset()
    env.close()
    print("done")

if __name__ == "__main__":
    run()