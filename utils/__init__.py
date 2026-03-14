"""
Utility helpers for batching, padding, and evaluation.
"""

import torch
import numpy as np
from typing import List, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Batching helpers
# ──────────────────────────────────────────────────────────────────────────────

def pad_node_features(
    batch: List[torch.Tensor],    # list of (N_i, C) tensors
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pad a list of variable-length node feature tensors to the same N_max.

    Returns
    -------
    padded  : (B, N_max, C)
    mask    : (B, N_max)  — True for real nodes, False for padding
    """
    B   = len(batch)
    C   = batch[0].shape[-1]
    Ns  = [x.shape[0] for x in batch]
    N   = max(Ns)

    padded = torch.zeros(B, N, C, dtype=batch[0].dtype)
    mask   = torch.zeros(B, N, dtype=torch.bool)

    for i, (x, n) in enumerate(zip(batch, Ns)):
        padded[i, :n] = x
        mask[i,   :n] = True

    return padded, mask


def pad_edge_index(
    batch: List[torch.Tensor],    # list of (2, E_i) tensors
    node_offsets: List[int],      # cumulative node counts for global indexing (optional)
) -> torch.Tensor:
    """
    Stack edge indices for a batch, padding shorter ones.
    Since each sample uses its own local node indices (the GCN processes
    each graph independently), we just pad to (B, 2, E_max).

    Returns
    -------
    padded_ei : (B, 2, E_max)  — padded with zeros; use mask separately
    """
    E_max = max(e.shape[-1] for e in batch) if batch else 0
    if E_max == 0:
        return torch.zeros(len(batch), 2, 1, dtype=torch.long)

    B      = len(batch)
    padded = torch.zeros(B, 2, E_max, dtype=torch.long)
    for i, ei in enumerate(batch):
        E = ei.shape[-1]
        if E > 0:
            padded[i, :, :E] = ei
    return padded


def batch_scene_graph(
    node_features_list: List[torch.Tensor],
    edge_index_list:    List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate a list of scene graphs into batched tensors.

    Returns
    -------
    node_features : (B, N_max, C)
    edge_index    : (B, 2, E_max)
    node_mask     : (B, N_max)  bool — True for real nodes
    """
    nf, mask = pad_node_features(node_features_list)
    ei       = pad_edge_index(edge_index_list, node_offsets=[])
    return nf, ei, mask


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────────────────────────────────────

def action_accuracy(
    pred_logits: torch.Tensor,   # (B, num_actions)
    gt_indices:  torch.Tensor,   # (B,)  ground-truth action class indices
) -> float:
    """Top-1 accuracy for action prediction."""
    preds = pred_logits.argmax(dim=-1)
    return (preds == gt_indices).float().mean().item()


def object_recall_at_k(
    pred_scores: torch.Tensor,   # (B, N)  raw scores
    gt_mask:     torch.Tensor,   # (B, N)  binary ground-truth mask
    k:           int = 3,
) -> float:
    """
    Recall@K: what fraction of ground-truth target nodes appear in the top-K predictions.
    """
    B, N    = pred_scores.shape
    topk    = pred_scores.topk(min(k, N), dim=-1).indices  # (B, k)
    correct = 0
    total   = 0
    for b in range(B):
        gt_ids    = gt_mask[b].nonzero(as_tuple=True)[0]
        if gt_ids.numel() == 0:
            continue
        total    += gt_ids.numel()
        for gt_id in gt_ids:
            if gt_id in topk[b]:
                correct += 1
    return correct / max(total, 1)


def plan_exact_match(
    pred_plan: List[str],
    gt_plan:   List[str],
) -> bool:
    """Whether the predicted token sequence exactly matches ground truth."""
    return pred_plan == gt_plan


def plan_prefix_score(
    pred_plan: List[str],
    gt_plan:   List[str],
) -> float:
    """
    Longest common prefix length / max(|pred|, |gt|).
    Partial credit metric for plan evaluation.
    """
    common = 0
    for p, g in zip(pred_plan, gt_plan):
        if p == g:
            common += 1
        else:
            break
    return common / max(len(pred_plan), len(gt_plan), 1)