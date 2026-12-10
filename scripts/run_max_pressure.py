import os, sys
sys.path.insert(0, "src")   # for closures and config
import sumo_rl
from closures import RoadClosures, candidate_edges

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

green = 30 # green duration
yellow = 3 # yellow duration
seed = 0 # seed

def build_phase_movements(env, ts_id):
    """List of (in_lane, out_lane) movements per green phase."""
    ts = env.unwrapped.env.traffic_signals[ts_id]
    links = ts.sumo.trafficlight.getControlledLinks(ts_id)
    phases = []
    for phase in ts.green_phases:
        moves = set()
        # collect green movements
        for i, c in enumerate(phase.state):
            if c in "Gg":
                for in_lane, out_lane, _ in links[i]:
                    moves.add((in_lane, out_lane))
        phases.append(sorted(moves))
    return phases

def phase_pressures(conn, movements, closed=()):
    """Phase pressure. Ignores movements into closed lanes;
    gives -1e9 if all target lanes for a phase are closed."""
    pressures = []
    for moves in movements:
        usable = [(i, o) for i, o in moves if o not in closed]
        if not usable:
            pressures.append(-1e9)
            continue
        # in_count - out_count
        pressures.append(sum(conn.lane.getLastStepVehicleNumber(i)
                             - conn.lane.getLastStepVehicleNumber(o)
                             for i, o in usable))
    return pressures

def choose_action(env, ts_id, conn, phase_moves, margin=0, closed=()):
    """Pick max-pressure phase (respecting margin)."""
    ts = env.unwrapped.env.traffic_signals[ts_id]
    pressures = phase_pressures(conn, phase_moves[ts_id], closed)
    current = ts.green_phase  # current green phase idx
    best = max(range(len(pressures)), key=pressures.__getitem__)
    if pressures[best] - pressures[current] <= margin:
        return current # keep current phase if gain is within margin
    return best

def make_policy(env, conn, closures, rng, margin=0, closure_aware=False):
    """closure_aware=True: skip movements into closed lanes."""
    phase_moves = {a: build_phase_movements(env, a) for a in env.agents}

    def act(obs):
        # pass closed lanes only when closure_aware is on
        closed = closures.closed_lanes if (closure_aware and closures is not None) else ()
        return {a: choose_action(env, a, conn, phase_moves, margin, closed) for a in env.agents}
    return act

def run(green=green, seed=seed):
    env = sumo_rl.parallel_env(
            net_file=NET, route_file=ROU, use_gui=False,
            num_seconds=3600, delta_time=green + yellow, yellow_time=yellow,
            min_green=5, fixed_ts=False,
            reward_fn="diff-waiting-time",
            sumo_seed=seed,
            out_csv_name="outputs/max_pressure",
            additional_sumo_cmd="--device.rerouting.probability 1 --device.rerouting.period 20 --ignore-route-errors true",
        )
    env.reset(seed=seed)
    conn = env.unwrapped.env.sumo
    closures = RoadClosures(conn, candidate_edges(NET), seed=seed)
    act = make_policy(env, conn, closures, None, margin=0) # raise margin to reduce switching

    # sim loop + road closures
    while env.agents:
        env.step(act(None))
        closures.step(conn.simulation.getTime())

    env.reset()
    env.close()
    print("done")

if __name__ == "__main__":
    run()