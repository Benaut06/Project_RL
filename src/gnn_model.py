import torch
import torch.nn as nn


def inverse_in_degree(edge_index, n_nodes):
    """1 / in-degree per node, shape [N, 1]. Topology only: compute once."""
    ones = torch.ones(edge_index.shape[1], device=edge_index.device)
    deg = torch.zeros(n_nodes, device=edge_index.device).index_add_(0, edge_index[1], ones)
    return (1.0 / deg.clamp(min=1.0)).unsqueeze(1)


class MessagePassingLayer(nn.Module):
    def __init__(self, hidden, edge_dim):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(hidden + edge_dim, hidden), nn.ReLU())
        self.w_self = nn.Linear(hidden, hidden)
        self.w_agg = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edge_index, edge_attr, inv_deg):
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], edge_attr], dim=-1))
        # mean-like aggregation via inv_deg
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg
        out = self.w_self(h) + self.w_agg(agg)
        return h + torch.relu(self.norm(out))


class GraphDQN(nn.Module):
    """x [N, F] -> Q-values [N, n_actions], one row per intersection."""

    def __init__(self, in_dim, edge_dim, hidden=64, n_layers=2, n_actions=2):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.layers = nn.ModuleList(
            [MessagePassingLayer(hidden, edge_dim) for _ in range(n_layers)])
        # shared MLP head across all nodes
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions))

    def forward(self, x, edge_index, edge_attr, inv_deg):
        h = self.embed(x)                                   # [N, H]
        for layer in self.layers:                           # each layer: +1 hop
            h = layer(h, edge_index, edge_attr, inv_deg)
        return self.head(h)                                 # [N, n_actions]



def make_batch_topology(edge_index, n_nodes, batch_size):
    """Topology for a batch of B identical graphs: [2, B*2E] and inv_deg [B*N, 1].
    Depends only on graph structure and B: compute once per batch size."""
    E2 = edge_index.shape[1]
    # shift node indices by b * n_nodes for each graph in the batch
    offsets = (torch.arange(batch_size, device=edge_index.device) * n_nodes).view(batch_size, 1, 1)
    ei = (edge_index.unsqueeze(0) + offsets)               # [B, 2, 2E]
    ei = ei.permute(1, 0, 2).reshape(2, batch_size * E2)   # [2, B*2E]
    inv = inverse_in_degree(edge_index, n_nodes).repeat(batch_size, 1)   # [B*N, 1]
    return ei, inv


def forward_batch(model, x, edge_attr, batch_topology):
    """x [B, N, F], edge_attr [B, 2E, D] -> Q [B, N, n_actions]."""
    B, N, F = x.shape
    ei_b, inv_b = batch_topology
    q = model(x.reshape(B * N, F), ei_b, edge_attr.reshape(-1, edge_attr.shape[-1]), inv_b)
    return q.view(B, N, -1)