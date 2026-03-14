"""
Scene Graph Data Structures and Loader.

Parses scene_graph.json into graph tensors suitable for GNN processing.
Each node is featurized using its label, color, type, and available operations.
Edges encode spatial/containment relationships between nodes.
"""

import json
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Node / Edge vocabulary maps
# ──────────────────────────────────────────────────────────────────────────────

NODE_TYPE_MAP: Dict[str, int] = {
    "floor":        0,
    "room":         1,
    "large_object": 2,
    "small_object": 3,
}

COLOR_MAP: Dict[str, int] = {
    "":       0,
    "black":  1,
    "blue":   2,
    "brown":  3,
    "green":  4,
    "orange": 5,
    "pink":   6,
    "purple": 7,
    "red":    8,
    "white":  9,
    "yellow": 10,
}

OPERATION_MAP: Dict[str, int] = {
    "":                  0,
    "pick":              1,
    "place_to":          2,
    "revolute_open":     3,
    "revolute_close":    4,
    "longitudinal_open": 5,
    "longitudinal_close":6,
    "finish":            7,
    "move":              8,
}

STATE_MAP: Dict[str, int] = {
    "":                  0,
    "revolute_close":    1,
    "revolute_open":     2,
    "longitudinal_close":3,
    "longitudinal_open": 4,
}

EDGE_TYPE_MAP: Dict[str, int] = {
    "in":       0,
    "on":       1,
    "near":     2,
    "contains": 3,
}

# Feature dimension = type(4) + color(11) + max_ops*op_vocab + state(5)
NUM_NODE_TYPES  = len(NODE_TYPE_MAP)
NUM_COLORS      = len(COLOR_MAP)
NUM_OPERATIONS  = len(OPERATION_MAP)
MAX_OPS_PER_NODE = 5           # pad/truncate to this many op slots
NUM_STATES      = len(STATE_MAP)

# Final node feature dim
NODE_FEAT_DIM = NUM_NODE_TYPES + NUM_COLORS + MAX_OPS_PER_NODE * NUM_OPERATIONS + NUM_STATES


# ──────────────────────────────────────────────────────────────────────────────
# Dataclasses
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SceneNode:
    id:         int
    node_type:  str
    color:      str
    label:      str
    operations: List[str]
    state:      str

    def to_feature_vector(self) -> np.ndarray:
        """One-hot encode all attributes into a fixed-length feature vector."""
        # (1) node type
        type_vec = np.zeros(NUM_NODE_TYPES, dtype=np.float32)
        type_vec[NODE_TYPE_MAP.get(self.node_type, 0)] = 1.0

        # (2) color
        color_vec = np.zeros(NUM_COLORS, dtype=np.float32)
        color_vec[COLOR_MAP.get(self.color, 0)] = 1.0

        # (3) operations — multi-hot over MAX_OPS_PER_NODE slots
        ops_vec = np.zeros(MAX_OPS_PER_NODE * NUM_OPERATIONS, dtype=np.float32)
        for slot, op in enumerate(self.operations[:MAX_OPS_PER_NODE]):
            op_idx = OPERATION_MAP.get(op, 0)
            ops_vec[slot * NUM_OPERATIONS + op_idx] = 1.0

        # (4) state
        state_vec = np.zeros(NUM_STATES, dtype=np.float32)
        state_vec[STATE_MAP.get(self.state, 0)] = 1.0

        return np.concatenate([type_vec, color_vec, ops_vec, state_vec])


@dataclass
class SceneEdge:
    id:         int
    edge_type:  str
    source:     int
    target:     int


@dataclass
class SceneGraph:
    nodes: List[SceneNode]
    edges: List[SceneEdge]

    # ── id → list-index remapping ──────────────────────────────────────────
    def _build_id_map(self) -> Dict[int, int]:
        return {node.id: idx for idx, node in enumerate(self.nodes)}

    def to_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            node_features : (N, NODE_FEAT_DIM)  float32
            edge_index    : (2, E)               long
        """
        id_map = self._build_id_map()

        node_features = torch.tensor(
            np.stack([n.to_feature_vector() for n in self.nodes]),
            dtype=torch.float32,
        )

        if self.edges:
            src = [id_map[e.source] for e in self.edges if e.source in id_map and e.target in id_map]
            tgt = [id_map[e.target] for e in self.edges if e.source in id_map and e.target in id_map]
            edge_index = torch.tensor([src, tgt], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        return node_features, edge_index

    def get_node_by_id(self, node_id: int) -> Optional[SceneNode]:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def get_node_labels(self) -> List[str]:
        return [n.label for n in self.nodes]

    def get_node_ids(self) -> List[int]:
        return [n.id for n in self.nodes]

    def __repr__(self) -> str:
        return f"SceneGraph(nodes={len(self.nodes)}, edges={len(self.edges)})"


# ──────────────────────────────────────────────────────────────────────────────
# Parser
# ──────────────────────────────────────────────────────────────────────────────

def parse_scene_graph(path) -> SceneGraph:
    """Load scene_graph.json and return a SceneGraph object."""
    with open(path, "r") as f:
        raw = json.load(f)

    nodes = [
        SceneNode(
            id        = n["id"],
            node_type = n["type"],
            color     = n["attributes"].get("color", ""),
            label     = n["attributes"].get("label", ""),
            operations= n["attributes"].get("operation", []),
            state     = n["attributes"].get("state", ""),
        )
        for n in raw["nodes"]
    ]

    edges = [
        SceneEdge(
            id        = e["id"],
            edge_type = e["type"],
            source    = e["source"],
            target    = e["target"],
        )
        for e in raw["edges"]
    ]

    return SceneGraph(nodes=nodes, edges=edges)