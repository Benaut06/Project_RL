import copy
import numpy as np
import torch
import torch.nn.functional as F
from gnn_model import forward_batch


# Replay buffer (dict + helpers) 
def make_buffer(capacity, n_nodes, x_dim, n_edges2, edge_dim):
    # preallocate arrays so we don't grow lists during training
    return {
        "x":   np.zeros((capacity, n_nodes, x_dim), np.float32),
        "ea":  np.zeros((capacity, n_edges2, edge_dim), np.float32),
        "a":   np.zeros((capacity, n_nodes), np.int64),
        "r":   np.zeros((capacity, n_nodes), np.float32),
        "x2":  np.zeros((capacity, n_nodes, x_dim), np.float32),
        "ea2": np.zeros((capacity, n_edges2, edge_dim), np.float32),
        "capacity": capacity, "ptr": 0, "size": 0,
    }


def buffer_add(buf, x, ea, a, r, x2, ea2):
    """Store a full-graph transition. No 'done' flag: episode end is
    truncation, so we always bootstrap."""
    i = buf["ptr"]
    buf["x"][i], buf["ea"][i], buf["a"][i], buf["r"][i] = x, ea, a, r
    buf["x2"][i], buf["ea2"][i] = x2, ea2
    buf["ptr"] = (i + 1) % buf["capacity"]
    buf["size"] = min(buf["size"] + 1, buf["capacity"])


def buffer_sample(buf, batch_size, rng, device="cpu"):
    # sample random indices with replacement
    idx = rng.integers(0, buf["size"], size=batch_size)
    keys = ["x", "ea", "a", "r", "x2", "ea2"]
    return {k: torch.from_numpy(buf[k][idx]).to(device) for k in keys}


#  Action selection 
def select_actions(model, x, ea, topo1, epsilon, n_actions, rng):
    N = x.shape[0]
    x = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)
    ea = torch.as_tensor(ea, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q = forward_batch(model, x, ea, topo1)[0]               # [N, A]
    greedy = q.argmax(dim=1).cpu().numpy()
    random_a = rng.integers(0, n_actions, size=N)
    # per-node eps-greedy mask
    explore = rng.random(N) < epsilon
    return np.where(explore, random_a, greedy)


#  Target & update 
def make_target(model):
    # freeze target weights so it only updates on sync
    target = copy.deepcopy(model)
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)
    return target


def dqn_update(model, target, optimizer, batch, topo_b, gamma, max_grad_norm=10.0):
    q = forward_batch(model, batch["x"], batch["ea"], topo_b)           # [B, N, A]
    q_taken = q.gather(2, batch["a"].unsqueeze(2)).squeeze(2)           # [B, N]
    with torch.no_grad():
        q_next = forward_batch(target, batch["x2"], batch["ea2"], topo_b).max(dim=2).values
        y = batch["r"] + gamma * q_next                                 # no (1 - done)
    loss = F.smooth_l1_loss(q_taken, y)                                 # mean over batch and nodes
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return float(loss.detach())


def sync_target(model, target):
    target.load_state_dict(model.state_dict())