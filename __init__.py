"""
robot_task_planner
==================
End-to-end robot task planning from natural-language instructions + scene graphs.

Quick start
-----------
    from robot_task_planner.agents import TaskPlannerAgent

    agent = TaskPlannerAgent("scene_graph.json")
    result = agent.plan("Your goal is to get the object to the pink freestanding rack.")
    print(result["low"])
    # ['move freestanding rack 12', 'place_to freestanding rack 12', 'finish floor 0']
"""

from .data   import parse_scene_graph, parse_instructions, NODE_FEAT_DIM
from .models import TaskPlannerModel, TaskPlannerConfig
from .agents import TaskPlannerAgent
from .train  import train, TrainingConfig

__all__ = [
    "parse_scene_graph", "parse_instructions", "NODE_FEAT_DIM",
    "TaskPlannerModel", "TaskPlannerConfig",
    "TaskPlannerAgent",
    "train", "TrainingConfig",
]

__version__ = "1.0.0"