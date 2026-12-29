"""agent-router-lab: evaluate routing between small and frontier models."""
from .core import RouterError, auroc, evaluate_policy, load_tasks, parse_task, route_task, select, sweep

__version__ = "0.1.0"
__all__ = ["RouterError", "auroc", "evaluate_policy", "load_tasks", "parse_task", "route_task", "select", "sweep"]
