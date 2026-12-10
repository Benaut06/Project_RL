import os
import sys

import numpy as np
import torch

# import modules from src/
sys.path.insert(0, "src")

from gnn_model import GraphDQN, make_batch_topology, forward_batch
from graph_obs import DirectedTLSGraph


NET = os.path.join("data", "sumo", "grid.net.xml")


def make_policy(env, conn, closures, rng, model_path):
    """
    Load trained GNN checkpoint and return a greedy policy
    for evaluate.py.

    Args:
        env        : sumo_rl.parallel_env
        conn       : TraCI connection
        closures   : RoadClosures or None
        rng        : rng (unused here, policy is greedy)
        model_path : path to .pt checkpoint

    Returns:
        act(obs) -> dict {agent_id: action}
    """

    device = torch.device("cpu")

    # weights_only=False since checkpoints also hold config/episode info.
    # Only load trusted files.
    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        # older torch versions
        checkpoint = torch.load(model_path, map_location=device)

    cfg = checkpoint["config"]

    print(
        f"[DQN] Loading model: {model_path} "
        f"(episode {checkpoint.get('episode', '?')})"
    )
    model = GraphDQN(
        in_dim=cfg["in_dim"],
        edge_dim=cfg["edge_dim"],
        hidden=cfg["hidden"],
        n_layers=cfg["n_layers"],
        n_actions=cfg["n_actions"]
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()  # inference mode

    n_actions = cfg["n_actions"]

    # IMPORTANT:
    # keep the same TLS ordering used when building the graph
    agent_ids = list(env.agents)

    graph = DirectedTLSGraph(NET, agent_ids)

    edge_index = graph.edge_index.to(device)

    N = len(agent_ids)

    # static topology for batch size 1
    topo1 = make_batch_topology(edge_index, N, 1)

    if len(agent_ids) == 0:
        raise ValueError("No traffic signals found in env.")

    if cfg["in_dim"] != 19:
        print(f"[DQN] Warning: in_dim={cfg['in_dim']}")

    if cfg["edge_dim"] != 6:
        raise ValueError(f"Unexpected edge_dim: {cfg['edge_dim']}")

    print(
        f"[DQN] Ready: {N} intersections, "
        f"{graph.n_edges} edges, {n_actions} actions"
    )

    def act(obs):
        # stack obs in agent_ids order
        x = np.stack(
            [obs[a] for a in agent_ids]
        ).astype(np.float32)

        x = torch.from_numpy(x).unsqueeze(0).to(device)

        # update edge attrs with current closures
        closed_lanes = (
            closures.closed_lanes if closures is not None else set()
        )

        _, edge_attr = graph(conn, closed_lanes)

        edge_attr = edge_attr.to(device).unsqueeze(0)

        # forward pass
        with torch.no_grad():
            q_values = forward_batch(
                model,
                x,
                edge_attr,
                topo1
            )[0]  # [N, n_actions]

        # greedy action per node
        actions = q_values.argmax(dim=1).cpu().numpy()

        # format for evaluate.py
        return {
            agent: int(actions[i])
            for i, agent in enumerate(agent_ids)
        }

    return act