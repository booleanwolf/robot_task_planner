"""
GCN Backbone.

A Graph Attention Network encoder that maps node features into a latent embedding.
Optionally accepts an instruction sentence embedding to condition graph encoding
(instruction-conditioned GCN: the instruction is concatenated to each node before conv).

Architecture
------------
    input_dim  → GAT(hidden_1) → swish → dropout
               → GAT(hidden_2) → swish → dropout
               → Linear(out_dim)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv
    _HAS_TORCH_GEOMETRIC = True
except ImportError:
    _HAS_TORCH_GEOMETRIC = False


# ──────────────────────────────────────────────────────────────────────────────
# Activation
# ──────────────────────────────────────────────────────────────────────────────

def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


# ──────────────────────────────────────────────────────────────────────────────
# Fallback: simple linear message-passing when torch_geometric is absent
# ──────────────────────────────────────────────────────────────────────────────

class SimpleGraphConv(nn.Module):
    """
    Lightweight substitute for GATConv that works without torch_geometric.
    Aggregates neighbor features via mean pooling, then applies a linear transform.
    Not as expressive as GAT but produces identically-shaped outputs.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        if edge_index.numel() > 0:
            src, tgt = edge_index
            # accumulate neighbor messages
            agg = torch.zeros_like(x)
            count = torch.zeros(N, 1, device=x.device)
            agg.index_add_(0, tgt, x[src])
            count.index_add_(0, tgt, torch.ones(src.size(0), 1, device=x.device))
            count = count.clamp(min=1.0)
            agg = agg / count
            # self + neighbor blend
            x = x + agg
        return self.lin(x)


# ──────────────────────────────────────────────────────────────────────────────
# Main GCN class
# ──────────────────────────────────────────────────────────────────────────────

class GCN(nn.Module):
    """
    Two-layer GAT encoder with optional instruction conditioning.

    Parameters
    ----------
    in_channels     : raw node feature dimension
    hidden_channels : intermediate GAT output dimension
    out_channels    : final node embedding dimension
    instr_dim       : dimension of the instruction sentence embedding
                      (0 = no conditioning)
    dropout         : dropout probability applied after each conv
    heads           : number of attention heads (GAT only)
    """

    def __init__(
        self,
        in_channels:     int,
        hidden_channels: int,
        out_channels:    int,
        instr_dim:       int   = 0,
        dropout:         float = 0.2,
        heads:           int   = 1,
    ):
        super().__init__()
        self.instr_dim = instr_dim
        self.dropout   = dropout

        # When instruction conditioning is on, the instruction embedding is
        # concatenated to each node feature before the first conv layer.
        first_in = in_channels + instr_dim

        if _HAS_TORCH_GEOMETRIC:
            self.conv1 = GATConv(first_in,      hidden_channels, heads=heads, concat=False)
            self.conv2 = GATConv(hidden_channels, out_channels,   heads=heads, concat=False)
        else:
            self.conv1 = SimpleGraphConv(first_in,       hidden_channels)
            self.conv2 = SimpleGraphConv(hidden_channels, out_channels)

        self.fc = nn.Linear(out_channels, out_channels)

    # ── forward ───────────────────────────────────────────────────────────────
    def forward(
        self,
        graph_data:   tuple,                          # (node_features, edge_index)
        instr_feat=None,     # (batch, instr_dim)  Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        graph_data  : tuple of
                        batch_x          (B, N, in_channels)
                        batch_edge_index (B, 2, E)  — per-sample edge index
        instr_feat  : optional sentence embedding  (B, instr_dim)

        Returns
        -------
        embeddings  : (B, N, out_channels)
        """
        batch_x, batch_edge_index = graph_data
        B = batch_x.shape[0]
        results = []

        for i in range(B):
            x          = batch_x[i]            # (N, in_channels)
            edge_index = batch_edge_index[i]   # (2, E_i)

            # ── instruction conditioning ───────────────────────────────────
            if instr_feat is not None and self.instr_dim > 0:
                instr = instr_feat[i].unsqueeze(0).expand(x.size(0), -1)  # (N, instr_dim)
                x = torch.cat([x, instr], dim=1)

            # ── conv 1 ────────────────────────────────────────────────────
            x = self.conv1(x, edge_index)
            x = swish(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            # ── conv 2 ────────────────────────────────────────────────────
            x = self.conv2(x, edge_index)
            x = swish(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            # ── projection ────────────────────────────────────────────────
            x = self.fc(x)
            results.append(x)

        return torch.stack(results)   # (B, N, out_channels)