import os, sys
sys.path.insert(0, "src")   # for closures and config
import sumo_rl
from closures import RoadClosures, candidate_edges

NET = os.path.join("data", "sumo", "grid.net.xml")
ROU = os.path.join("data", "sumo", "grid.rou.xml")
os.makedirs("outputs", exist_ok=True)

green = 7 # green duration
yellow = 3 # yellow duration
seed = 0 # seed


def make_policy(env, conn, closures, rng, green_steps=1):
    """Fixed-time baseline: advance phase every `green_steps` decision steps.
    Effective green ≈ green_steps * delta_time - yellow."""
    n_act = {a: env.action_space(a).n for a in env.agents}
    step = [0]

    def act(obs):
        phase = step[0] // green_steps
        step[0] += 1
        # cycle phases per TLS
        return {a: phase % n_act[a] for a in env.agents}
    return act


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
    conn = env.unwrapped.env.sumo          # TraCI handle (available after reset)
    closures = RoadClosures(conn, candidate_edges(NET), seed=seed)
    act = make_policy(env, conn, closures, None, green_steps=1)  # delta_time = green + yellow: advances every step

    # sim loop + road closures
    while env.agents:
        env.step(act(None))
        closures.step(conn.simulation.getTime())

    env.reset()
    env.close()
    print("done")

if __name__ == "__main__":
    run()