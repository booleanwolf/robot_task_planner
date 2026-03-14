"""
Instruction Loader.

Parses instr.json into typed Instruction objects.
Each instruction has:
    - id       : unique integer
    - type     : task category string (e.g. "move_place_to_finish")
    - high     : natural-language instruction for the model
    - low      : ground-truth sequence of low-level action strings
"""

import json
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Low-level action token parser
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LowLevelAction:
    """
    Represents one decoded low-level action token.

    Examples
    --------
    "move freestanding rack 12"   → verb="move",     target="freestanding rack", node_id=12
    "place_to bookcase 8"         → verb="place_to", target="bookcase",          node_id=8
    "finish floor 0"              → verb="finish",   target="floor",             node_id=0
    "pick book 43"                → verb="pick",     target="book",              node_id=43
    """
    raw:     str
    verb:    str
    target:  str          # label of the target node
    node_id: int          # id of the target node

    @classmethod
    def from_string(cls, token: str) -> "LowLevelAction":
        parts = token.strip().split()
        if len(parts) < 2:
            return cls(raw=token, verb=token, target="", node_id=-1)

        # The last part is always the node id
        try:
            node_id = int(parts[-1])
        except ValueError:
            node_id = -1

        verb   = parts[0]
        target = " ".join(parts[1:-1]) if len(parts) > 2 else ""
        return cls(raw=token, verb=verb, target=target, node_id=node_id)

    def __repr__(self) -> str:
        return f"LowLevelAction({self.verb!r} → {self.target!r}[{self.node_id}])"


# ──────────────────────────────────────────────────────────────────────────────
# Instruction dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Instruction:
    id:          int
    task_type:   str
    high:        str                        # natural-language instruction
    low_raw:     List[str]                  # raw low-level tokens
    low_actions: List[LowLevelAction] = field(default_factory=list)

    def __post_init__(self):
        self.low_actions = [LowLevelAction.from_string(tok) for tok in self.low_raw]

    @property
    def target_node_ids(self) -> List[int]:
        """All node ids referenced in the low-level plan."""
        return [a.node_id for a in self.low_actions if a.node_id >= 0]

    @property
    def primary_verb(self) -> str:
        """The first action verb in the plan."""
        return self.low_actions[0].verb if self.low_actions else ""

    def __repr__(self) -> str:
        return (
            f"Instruction(id={self.id}, type={self.task_type!r}, "
            f"steps={len(self.low_actions)})"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Parser
# ──────────────────────────────────────────────────────────────────────────────

def parse_instructions(path) -> List[Instruction]:
    """Load instr.json and return a list of Instruction objects."""
    with open(path, "r") as f:
        raw = json.load(f)

    # Support both a bare list and {"instructions": [...]} wrapper
    if isinstance(raw, dict):
        items = raw.get("instructions", raw.get("data", list(raw.values())[0]))
    else:
        items = raw

    return [
        Instruction(
            id        = item["id"],
            task_type = item.get("type", "unknown"),
            high      = item["high"],
            low_raw   = item.get("low", []),
        )
        for item in items
    ]


def get_instruction_by_id(instructions: List[Instruction], instr_id: int) -> Optional[Instruction]:
    for instr in instructions:
        if instr.id == instr_id:
            return instr
    return None