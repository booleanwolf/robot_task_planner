"""
Training Pipeline
=================
Trains the TaskPlannerModel on (scene_graph, instruction, low_plan) triples.

Loss
----
    total_loss = α * action_loss + β * object_loss

    action_loss : CrossEntropy over predicted verbs vs ground-truth verb
    object_loss : BCEWithLogits over per-node object scores vs GT node mask
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from typing import List, Optional, Dict
from dataclasses import dataclass, field

from data   import (
    SceneGraph, Instruction,
    parse_scene_graph, parse_instructions,
    NODE_FEAT_DIM, OPERATION_MAP,
)
from models import TaskPlannerModel, TaskPlannerConfig
from utils  import (
    batch_scene_graph,
    action_accuracy, object_recall_at_k,
    plan_exact_match, plan_prefix_score,
)


# ──────────────────────────────────────────────────────────────────────────────
# Training config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    lr:             float = 1e-4
    weight_decay:   float = 1e-4
    epochs:         int   = 50
    action_weight:  float = 1.0
    object_weight:  float = 1.0
    grad_clip:      float = 1.0
    save_dir:       str   = "checkpoints"
    log_interval:   int   = 10


# ──────────────────────────────────────────────────────────────────────────────
# Dataset helpers
# ──────────────────────────────────────────────────────────────────────────────

ACTION_VOCAB = [
    "move", "pick", "place_to", "revolute_open", "revolute_close",
    "longitudinal_open", "longitudinal_close", "finish",
]
ACTION_TO_IDX = {v: i for i, v in enumerate(ACTION_VOCAB)}


def _gt_action_index(instruction: Instruction) -> int:
    """Ground-truth action class = the verb of the first low-level token."""
    if instruction.low_actions:
        return ACTION_TO_IDX.get(instruction.low_actions[0].verb, 0)
    return 0


def _gt_object_mask(
    instruction: Instruction,
    scene_graph:  SceneGraph,
) -> torch.Tensor:
    """
    Binary mask (N,) — 1 for every node that appears in the low-level plan.
    """
    N        = len(scene_graph.nodes)
    node_ids = scene_graph.get_node_ids()
    target_ids = set(instruction.target_node_ids)

    mask = torch.zeros(N, dtype=torch.float32)
    for i, nid in enumerate(node_ids):
        if nid in target_ids:
            mask[i] = 1.0
    return mask


# ──────────────────────────────────────────────────────────────────────────────
# Single-step training helper
# ──────────────────────────────────────────────────────────────────────────────

def train_step(
    model:         TaskPlannerModel,
    optimizer:     torch.optim.Optimizer,
    scene_graph:   SceneGraph,
    instructions:  List[Instruction],
    cfg:           TrainingConfig,
    device:        torch.device,
) -> Dict[str, float]:
    """
    One gradient update over a batch of instructions on the same scene graph.
    """
    model.train()

    # ── prepare batch tensors ─────────────────────────────────────────────────
    nf, ei   = scene_graph.to_tensors()
    nf, ei   = nf.to(device), ei.to(device)
    B        = len(instructions)

    # broadcast scene graph to batch size
    nf_batch = nf.unsqueeze(0).expand(B, -1, -1)  # (B, N, C)
    ei_batch = ei.unsqueeze(0).expand(B, -1, -1)  # (B, 2, E)

    texts    = [instr.high for instr in instructions]

    # ── ground truth ──────────────────────────────────────────────────────────
    gt_action = torch.tensor(
        [_gt_action_index(i) for i in instructions],
        dtype=torch.long, device=device,
    )  # (B,)

    gt_object = torch.stack(
        [_gt_object_mask(i, scene_graph) for i in instructions]
    ).to(device)   # (B, N)

    # ── forward ───────────────────────────────────────────────────────────────
    action_logits, object_scores = model(texts, nf_batch, ei_batch)

    # ── losses ────────────────────────────────────────────────────────────────
    action_loss = F.cross_entropy(action_logits, gt_action)
    object_loss = F.binary_cross_entropy_with_logits(object_scores, gt_object)

    total_loss  = cfg.action_weight * action_loss + cfg.object_weight * object_loss

    # ── backward ──────────────────────────────────────────────────────────────
    optimizer.zero_grad()
    total_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()

    return {
        "total_loss":  total_loss.item(),
        "action_loss": action_loss.item(),
        "object_loss": object_loss.item(),
        "action_acc":  action_accuracy(action_logits, gt_action),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:        TaskPlannerModel,
    scene_graph:  SceneGraph,
    instructions: List[Instruction],
    device:       torch.device,
    verbose:      bool = False,
) -> Dict[str, float]:
    model.eval()
    nf, ei = scene_graph.to_tensors()
    nf, ei = nf.to(device), ei.to(device)
    B      = len(instructions)

    nf_batch = nf.unsqueeze(0).expand(B, -1, -1)
    ei_batch = ei.unsqueeze(0).expand(B, -1, -1)
    texts    = [i.high for i in instructions]

    gt_action = torch.tensor([_gt_action_index(i) for i in instructions], device=device)
    gt_object = torch.stack([_gt_object_mask(i, scene_graph) for i in instructions]).to(device)

    action_logits, object_scores = model(texts, nf_batch, ei_batch)

    metrics = {
        "action_acc":        action_accuracy(action_logits, gt_action),
        "object_recall@3":   object_recall_at_k(object_scores, gt_object, k=3),
        "object_recall@5":   object_recall_at_k(object_scores, gt_object, k=5),
    }

    if verbose:
        for i, instr in enumerate(instructions[:5]):
            pred_verb  = model.config.action_vocab[action_logits[i].argmax().item()]
            gt_verb    = ACTION_VOCAB[gt_action[i].item()]
            print(f"  [{i}] GT: {gt_verb!r}  Pred: {pred_verb!r}  ── {instr.high[:60]}")

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Full training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(
    scene_graph_path: str,
    instr_path:       str,
    model_config:     Optional[TaskPlannerConfig] = None,
    train_cfg:        Optional[TrainingConfig]    = None,
    device:           str = "cpu",
) -> TaskPlannerModel:
    """
    Full training loop.

    Parameters
    ----------
    scene_graph_path : path to scene_graph.json
    instr_path       : path to instr.json
    model_config     : TaskPlannerConfig (defaults used if None)
    train_cfg        : TrainingConfig    (defaults used if None)
    device           : "cpu" or "cuda"

    Returns
    -------
    Trained TaskPlannerModel
    """
    dev    = torch.device(device)
    t_cfg  = train_cfg  or TrainingConfig()
    m_cfg  = model_config or TaskPlannerConfig(sg_in_channels=NODE_FEAT_DIM)

    sg     = parse_scene_graph(scene_graph_path)
    instrs = parse_instructions(instr_path)

    model     = TaskPlannerModel(m_cfg).to(dev)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=t_cfg.lr,
        weight_decay=t_cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=t_cfg.epochs)

    save_dir = Path(t_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] Scene graph : {sg}")
    print(f"[Train] Instructions: {len(instrs)}")
    print(f"[Train] Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[Train] Device      : {dev}\n")

    best_acc = 0.0

    for epoch in range(1, t_cfg.epochs + 1):
        metrics = train_step(model, optimizer, sg, instrs, t_cfg, dev)
        scheduler.step()

        if epoch % t_cfg.log_interval == 0 or epoch == 1:
            eval_m = evaluate(model, sg, instrs, dev)
            print(
                f"Epoch {epoch:03d}/{t_cfg.epochs} │ "
                f"loss={metrics['total_loss']:.4f} │ "
                f"action_loss={metrics['action_loss']:.4f} │ "
                f"object_loss={metrics['object_loss']:.4f} │ "
                f"action_acc={eval_m['action_acc']:.3f} │ "
                f"recall@3={eval_m['object_recall@3']:.3f}"
            )

            if eval_m["action_acc"] > best_acc:
                best_acc = eval_m["action_acc"]
                ckpt     = save_dir / "best_model.pt"
                torch.save(model.state_dict(), ckpt)
                print(f"  ✓ Saved best model → {ckpt}")

    return model