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

def build_phase_movements(env, ts_id):
    """Pour chaque phase verte : liste de couples (voie_entrée, voie_sortie)."""
    ts = env.unwrapped.env.traffic_signals[ts_id]
    links = ts.sumo.trafficlight.getControlledLinks(ts_id)
    phases = []
    for phase in ts.green_phases:
        moves = set()
        for i, c in enumerate(phase.state):
            if c in "Gg":
                for in_lane, out_lane, _ in links[i]:
                    moves.add((in_lane, out_lane))
        phases.append(sorted(moves))
    return phases

def phase_pressures(conn, movements):
    """Calcule la pression de chaque phase (ensemble de mouvement compatible)"""
    pressures = []
    for moves in movements:
        p = 0
        for in_lane, out_lane in moves:
            n_in = conn.lane.getLastStepVehicleNumber(in_lane)
            n_out = conn.lane.getLastStepVehicleNumber(out_lane)
            p += n_in - n_out
        pressures.append(p)
    return pressures

def choose_action(env, ts_id, conn, phase_moves, margin=0):
    """Choisit l'action pour laquelle la pression est maximale"""
    ts = env.unwrapped.env.traffic_signals[ts_id]
    pressures = phase_pressures(conn, phase_moves[ts_id])
    current = ts.green_phase  # index de la phase verte active
    best = max(range(len(pressures)), key=pressures.__getitem__)
    if pressures[best] - pressures[current] <= margin:
        return current # si pas assez d'écart, on reste
    return best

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
    phase_moves = {a: build_phase_movements(env, a) for a in env.agents}
    step = 1

    while env.agents:
        actions = {a: choose_action(env, a, conn, phase_moves, margin=0) for a in env.agents} # modifier la marge pour des changements moins fréquents
        env.step(actions)
        closures.step(conn.simulation.getTime())
        step += 1

    env.reset()
    env.close()
    print("fini")

if __name__ == "__main__":
    run()