def build_phase_lanes(env, ts_id):
    # incoming lanes that get green in each green phase
    ts = env.unwrapped.env.traffic_signals[ts_id]
    links = ts.sumo.trafficlight.getControlledLinks(ts_id)
    phases = []
    for phase in ts.green_phases:
        lanes = set()
        for i, c in enumerate(phase.state):
            if c in "Gg":
                for in_lane, _, _ in links[i]:
                    lanes.add(in_lane)
        phases.append(sorted(lanes))
    return phases