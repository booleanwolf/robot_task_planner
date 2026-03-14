#!/usr/bin/env python3
"""
main.py — Robot Task Planning Pipeline
=======================================

Pipeline:
    1. Parse scene_graph.json  →  SceneGraph
    2. Parse instr.json        →  List[Instruction]
    3. Build TaskPlannerModel
    4. (Optional) Train on the instructions
    5. Run inference: predict low-level plan from scene graph + high instruction

Usage
-----
    # Inference only (untrained model, random weights)
    python main.py --scene_graph scene_graph.json --instr instr.json

    # With training
    python main.py --scene_graph scene_graph.json --instr instr.json --train --epochs 30

    # With a saved checkpoint
    python main.py --scene_graph scene_graph.json --instr instr.json --checkpoint checkpoints/best_model.pt
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import torch

sys.path.insert(0, str(Path(__file__).parent))

from data   import parse_scene_graph, parse_instructions, NODE_FEAT_DIM, SceneGraph, SceneNode
from models import TaskPlannerModel, TaskPlannerConfig
from train  import train, TrainingConfig


# ──────────────────────────────────────────────────────────────────────────────
# Plan construction
# ──────────────────────────────────────────────────────────────────────────────

# Maps a task type to a sequence of verb slots.
# "__target__" is filled by the predicted target node; "floor" emits a finish token.
PLAN_TEMPLATES = {
    "move_place_to_finish": ["move",    "__target__", "place_to", "__target__", "finish", "floor"],
    "pick_place_to_finish": ["pick",    "__target__", "place_to", "__target__", "finish", "floor"],
    "open_revolute":        ["move",    "__target__", "revolute_open",  "__target__"],
    "close_revolute":       ["move",    "__target__", "revolute_close", "__target__"],
    "open_longitudinal":    ["move",    "__target__", "longitudinal_open",  "__target__"],
    "close_longitudinal":   ["move",    "__target__", "longitudinal_close", "__target__"],
    "pick":                 ["pick",    "__target__"],
    "default":              ["move",    "__target__", "finish", "floor"],
}


def _floor_node_id(sg: SceneGraph) -> int:
    for n in sg.nodes:
        if n.node_type == "floor":
            return n.id
    return 0


def _infer_task_type(action_verb: str, target_node: Optional[SceneNode]) -> str:
    ops = target_node.operations if target_node else []
    if action_verb == "pick":
        return "pick_place_to_finish"
    if action_verb in ("revolute_open", "revolute_close", "longitudinal_open", "longitudinal_close"):
        return action_verb
    if "place_to" in ops:
        return "move_place_to_finish"
    return "default"


def build_low_plan(
    sg: SceneGraph,
    action_verb: str,
    target_nodes: List[SceneNode],
    task_type: Optional[str] = None,
) -> List[str]:
    """Expand (verb, target nodes) into a low-level token sequence."""
    if not target_nodes:
        return [f"finish floor {_floor_node_id(sg)}"]

    primary  = target_nodes[0]
    key      = task_type or _infer_task_type(action_verb, primary)
    tmpl     = PLAN_TEMPLATES.get(key, PLAN_TEMPLATES["default"])
    floor_id = _floor_node_id(sg)
    tokens   = []
    verb     = action_verb

    for slot in tmpl:
        if slot == "__target__":
            tokens.append(f"{verb} {primary.label} {primary.id}")
            verb = "place_to"          # subsequent __target__ slots use place_to
        elif slot == "floor":
            tokens.append(f"finish floor {floor_id}")
        else:
            node = target_nodes[min(1, len(target_nodes) - 1)]
            tokens.append(f"{slot} {node.label} {node.id}")

    return tokens


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robot Task Planner")
    p.add_argument("--scene_graph", default="scene_graph.json", help="Path to scene_graph.json")
    p.add_argument("--instr",       default="instr.json",       help="Path to instr.json")
    p.add_argument("--checkpoint",  default=None,               help="Path to model checkpoint")
    p.add_argument("--train",       action="store_true",        help="Run training before inference")
    p.add_argument("--epochs",      type=int, default=20,       help="Training epochs")
    p.add_argument("--device",      default="cpu",              help="torch device")
    p.add_argument("--d_model",     type=int, default=64,       help="Latent dimension")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    dev  = torch.device(args.device)

    print("=" * 60)
    print("  Robot Task Planner")
    print("=" * 60)

    # 1. Parse data
    print(f"\n[1] Loading scene graph : {args.scene_graph}")
    sg = parse_scene_graph(args.scene_graph)
    print(f"    {sg}  (node feature dim = {NODE_FEAT_DIM})")

    print(f"\n[2] Loading instructions: {args.instr}")
    instructions = parse_instructions(args.instr)
    print(f"    {len(instructions)} instructions loaded")
    for instr in instructions[:3]:
        print(f"    [{instr.id}] {instr.high[:55]!r}  →  {instr.low_raw}")

    # 2. Model config
    model_cfg = TaskPlannerConfig(
        sg_in_channels     = NODE_FEAT_DIM,
        sg_hidden_channels = args.d_model,
        sg_out_channels    = args.d_model,
        d_model            = args.d_model,
        text_model_name    = None,           # BoW fallback (no download needed)
        nhead              = 4,
        dim_feedforward    = args.d_model * 4,
    )

    # 3. Training
    if args.train:
        print(f"\n[3] Training for {args.epochs} epochs ...")
        train_cfg = TrainingConfig(epochs=args.epochs, log_interval=max(1, args.epochs // 5))
        model = train(
            scene_graph_path = args.scene_graph,
            instr_path       = args.instr,
            model_config     = model_cfg,
            train_cfg        = train_cfg,
            device           = args.device,
        )
        print("    Training complete.")
    else:
        print("\n[3] Skipping training (use --train to enable)")
        model = TaskPlannerModel(model_cfg).to(dev)
        if args.checkpoint:
            state = torch.load(args.checkpoint, map_location=dev)
            model.load_state_dict(state)
            print(f"    Loaded checkpoint: {args.checkpoint}")

    model.eval()

    # 4. Inference: scene_graph + instr.high → instr.low
    print("\n[4] Inference: predicting low-level plans ...\n")
    nf, ei = sg.to_tensors()
    nf, ei = nf.to(dev), ei.to(dev)

    exact_matches = 0
    prefix_total  = 0.0

    for instr in instructions:
        pred = model.predict(
            instruction   = instr.high,
            node_features = nf,
            edge_index    = ei,
            top_k_objects = 3,
        )

        verb         = pred["action"]
        target_nodes = [sg.nodes[i] for i in pred["top_objects"] if i < len(sg.nodes)]
        pred_low     = build_low_plan(sg, verb, target_nodes)

        match  = pred_low == instr.low_raw
        common = sum(1 for p, g in zip(pred_low, instr.low_raw) if p == g)
        prefix = common / max(len(pred_low), len(instr.low_raw), 1)

        exact_matches += int(match)
        prefix_total  += prefix

        print(f"{'─'*60}")
        print(f"  [{instr.id}] {instr.high}")
        print(f"  GT   low : {instr.low_raw}")
        print(f"  Pred low : {pred_low}")
        print(f"  Exact: {match}  |  Prefix score: {prefix:.2f}")

    n = len(instructions)
    print(f"\n{'='*60}")
    print(f"  Exact match : {exact_matches}/{n}  ({exact_matches/n:.1%})")
    print(f"  Avg prefix  : {prefix_total/n:.3f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
