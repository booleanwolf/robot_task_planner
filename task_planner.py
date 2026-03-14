"""
TaskPlannerModel
================
End-to-end robot task planning model.

Architecture
------------
                     ┌─────────────┐
    instruction ───► │ TextEncoder │ ──► text_emb (B, embed_dim)
                     └─────────────┘           │
                                                │  instruction-conditioned
                     ┌─────────────┐           │
    scene_graph ───► │     GCN     │ ──► sg_emb (B, N_sg, d_model)
                     └─────────────┘           │
                                                ▼
                              ┌────────────────────────────┐
                              │  Transformer  (src=text,   │
                              │              tgt=sg_emb)   │
                              └────────────────────────────┘
                                               │
                            ┌──────────────────┴──────────────────┐
                            ▼                                       ▼
                     ┌─────────────┐                       ┌──────────────┐
                     │ ActionHead  │                       │  ObjectHead  │
                     └─────────────┘                       └──────────────┘
                     (num_action logits)               (N_sg object scores)

The ActionHead predicts WHICH verb to execute next.
The ObjectHead scores every scene-graph node as the likely target object.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .models.gcn          import GCN
from .models.text_encoder import TextEncoder


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TaskPlannerConfig:
    # ── graph encoder ─────────────────────────────────────────────────────────
    sg_in_channels:      int   = 66    # NODE_FEAT_DIM from data/scene_graph.py
    sg_hidden_channels:  int   = 128
    sg_out_channels:     int   = 256
    gcn_dropout:         float = 0.2
    gcn_heads:           int   = 2

    # ── text encoder ──────────────────────────────────────────────────────────
    text_model_name:     str   = "all-MiniLM-L6-v2"   # or None for BoW fallback
    freeze_text_encoder: bool  = True

    # ── shared latent dim ────────────────────────────────────────────────────
    d_model:             int   = 256

    # ── transformer decoder ──────────────────────────────────────────────────
    nhead:               int   = 4
    num_encoder_layers:  int   = 2
    num_decoder_layers:  int   = 2
    dim_feedforward:     int   = 512
    transformer_dropout: float = 0.1

    # ── output heads ─────────────────────────────────────────────────────────
    # action classes = verbs the robot can execute
    action_vocab: List[str] = field(default_factory=lambda: [
        "move", "pick", "place_to", "revolute_open", "revolute_close",
        "longitudinal_open", "longitudinal_close", "finish",
    ])

    @property
    def num_actions(self) -> int:
        return len(self.action_vocab)


# ──────────────────────────────────────────────────────────────────────────────
# Projection helper
# ──────────────────────────────────────────────────────────────────────────────

def _proj_layer(in_dim: int, out_dim: int) -> nn.Sequential:
    """Linear + LayerNorm projection."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.LayerNorm(out_dim),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main model
# ──────────────────────────────────────────────────────────────────────────────

class TaskPlannerModel(nn.Module):
    """
    Parameters
    ----------
    config : TaskPlannerConfig
    """

    def __init__(self, config: TaskPlannerConfig):
        super().__init__()
        self.config = config
        C = config  # shorthand

        # ── text encoder ──────────────────────────────────────────────────────
        self.text_encoder = TextEncoder(
            model_name = C.text_model_name,
            freeze     = C.freeze_text_encoder,
        )
        # project text embedding → d_model  (single vector, not token sequence)
        self.text_proj = _proj_layer(self.text_encoder.embed_dim, C.d_model)

        # ── scene-graph GCN  ─────────────────────────────────────────────────
        # instruction conditioned: instr_dim injected at each node
        self.sg_encoder = GCN(
            in_channels     = C.sg_in_channels,
            hidden_channels = C.sg_hidden_channels,
            out_channels    = C.sg_out_channels,
            instr_dim       = C.d_model,          # instruction conditioning
            dropout         = C.gcn_dropout,
            heads           = C.gcn_heads,
        )
        # project GCN output → d_model
        self.graph_proj = _proj_layer(C.sg_out_channels, C.d_model)

        # ── transformer decoder ───────────────────────────────────────────────
        # src = instruction (1 token), tgt = graph nodes (N tokens)
        self.decoder = nn.Transformer(
            d_model           = C.d_model,
            nhead             = C.nhead,
            num_encoder_layers= C.num_encoder_layers,
            num_decoder_layers= C.num_decoder_layers,
            dim_feedforward   = C.dim_feedforward,
            dropout           = C.transformer_dropout,
            batch_first       = True,
        )

        # ── action head  ─────────────────────────────────────────────────────
        # pools over ALL node embeddings → single action distribution
        hide_a = max(C.d_model // 2, C.num_actions * 2)
        self.action_pool = nn.AdaptiveAvgPool1d(1)   # (B, d_model, N) → (B, d_model, 1)
        self.action_head = nn.Sequential(
            nn.Linear(C.d_model, hide_a),
            nn.LayerNorm(hide_a),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(hide_a, C.num_actions),
        )

        # ── object head  ─────────────────────────────────────────────────────
        # per-node scoring → which node is the target object
        hide_o = int(math.sqrt(C.d_model))
        self.object_head = nn.Sequential(
            nn.Linear(C.d_model, hide_o),
            nn.LayerNorm(hide_o),
            nn.LeakyReLU(),
            nn.Linear(hide_o, 1),
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def _encode_instruction(
        self,
        instructions: List[str],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Returns
        -------
        text_emb : (B, 1, d_model)  — kept as a sequence of length 1
                   so the Transformer receives it as a src sequence
        """
        raw_emb  = self.text_encoder.encode(instructions, device=device)  # (B, embed_dim)
        proj_emb = self.text_proj(raw_emb)                                 # (B, d_model)
        return proj_emb.unsqueeze(1)                                       # (B, 1, d_model)

    def _encode_scene_graph(
        self,
        node_features: torch.Tensor,    # (B, N, sg_in_channels)
        edge_index:    torch.Tensor,    # (B, 2, E)
        instr_emb:     torch.Tensor,    # (B, d_model)
    ) -> torch.Tensor:
        """
        Returns
        -------
        sg_emb : (B, N, d_model)
        """
        sg_raw = self.sg_encoder(
            graph_data = (node_features, edge_index),
            instr_feat = instr_emb,
        )  # (B, N, sg_out_channels)
        return self.graph_proj(sg_raw)   # (B, N, d_model)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        instructions:  List[str],       # length B
        node_features: torch.Tensor,    # (B, N, sg_in_channels)
        edge_index:    torch.Tensor,    # (B, 2, E)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        action_logits  : (B, num_actions)   — unnormalized action class scores
        object_scores  : (B, N)             — per-node target object scores
        """
        device = node_features.device

        # 1. encode instruction
        text_seq = self._encode_instruction(instructions, device)     # (B, 1, d_model)
        instr_emb = text_seq.squeeze(1)                               # (B, d_model)

        # 2. encode scene graph (instruction-conditioned)
        sg_emb = self._encode_scene_graph(node_features, edge_index, instr_emb)
        # (B, N, d_model)

        # 3. transformer: src=instruction, tgt=graph nodes
        out = self.decoder(src=text_seq, tgt=sg_emb)                  # (B, N, d_model)

        # 4. action head  — pool over nodes
        pooled        = self.action_pool(out.permute(0, 2, 1))        # (B, d_model, 1)
        action_logits = self.action_head(pooled.squeeze(-1))          # (B, num_actions)

        # 5. object head  — per-node score
        obj_flat      = out.reshape(-1, self.config.d_model)          # (B*N, d_model)
        object_scores = self.object_head(obj_flat)                    # (B*N, 1)
        object_scores = object_scores.reshape(out.shape[0], out.shape[1])  # (B, N)

        return action_logits, object_scores

    # ── inference convenience ─────────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self,
        instruction:   str,
        node_features: torch.Tensor,   # (N, sg_in_channels)
        edge_index:    torch.Tensor,   # (2, E)
        top_k_objects: int = 3,
    ) -> dict:
        """
        Single-sample inference. Returns a human-readable prediction dict.

        Returns
        -------
        {
          "action":         str,           top predicted verb
          "action_probs":   dict,          all verb probabilities
          "top_objects":    List[int],     top-k node indices
          "object_scores":  List[float],   corresponding scores
        }
        """
        self.eval()
        device = node_features.device

        # add batch dim
        nf = node_features.unsqueeze(0)  # (1, N, C)
        ei = edge_index.unsqueeze(0)     # (1, 2, E)

        action_logits, object_scores = self.forward([instruction], nf, ei)

        action_probs = torch.softmax(action_logits[0], dim=-1)
        top_action   = self.config.action_vocab[action_probs.argmax().item()]

        obj_probs    = torch.sigmoid(object_scores[0])
        topk_vals, topk_idx = obj_probs.topk(min(top_k_objects, obj_probs.shape[0]))

        return {
            "action":       top_action,
            "action_probs": {
                v: round(action_probs[i].item(), 4)
                for i, v in enumerate(self.config.action_vocab)
            },
            "top_objects":   topk_idx.tolist(),
            "object_scores": [round(v.item(), 4) for v in topk_vals],
        }