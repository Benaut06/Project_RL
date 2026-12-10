import matplotlib.pyplot as plt

COL = {"r": "red", "R": "red", "y": "gold", "Y": "gold",
       "g": "limegreen", "G": "green"}


def _end_segment(shape, length=12.0):
    """Segment à la fin d'une voie."""
    (x1, y1), (x2, y2) = shape[-2], shape[-1]
    dx, dy = x2 - x1, y2 - y1
    d = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    k = min(length, d) / d
    return [x2 - dx * k, x2], [y2 - dy * k, y2]


def plot_state(conn, closed_lanes=(), ax=None, title=None, show_vehicles=True):
    ax = ax or plt.subplots(figsize=(9, 9))[1]
    lanes = [l for l in conn.lane.getIDList() if not l.startswith(":")]

    # nombre de voies fermées par route
    by_edge = {}
    for l in lanes:
        e = l.rsplit("_", 1)[0]
        by_edge.setdefault(e, []).append(l)
    for e, ls in by_edge.items():
        n_closed = sum(l in closed_lanes for l in ls)
        color = "red" if n_closed == len(ls) else "orange" if n_closed else "lightgray"
        lw = 3 if n_closed else 1.5
        for l in ls:
            xs, ys = zip(*conn.lane.getShape(l))
            ax.plot(xs, ys, color=color, lw=lw, zorder=1,
                    solid_capstyle="butt")

    # signaux : une couleur par voie entrante
    for tls in conn.trafficlight.getIDList():
        state = conn.trafficlight.getRedYellowGreenState(tls)
        for i, links in enumerate(conn.trafficlight.getControlledLinks(tls)):
            if not links:
                continue
            in_lane = links[0][0]
            xs, ys = _end_segment(conn.lane.getShape(in_lane))
            ax.plot(xs, ys, color=COL.get(state[i], "gray"), lw=4,
                    zorder=3, solid_capstyle="butt")

    if show_vehicles:
        pts = [conn.vehicle.getPosition(v) for v in conn.vehicle.getIDList()]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=8, c="royalblue", zorder=2)

    ax.set_aspect("equal")
    ax.axis("off")
    t = conn.simulation.getTime()
    ax.set_title(title or f"t = {t:.0f} s")
    return ax