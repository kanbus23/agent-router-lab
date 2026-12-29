"""Simulate hierarchical agent task routing between a small/fast model and a frontier model.

Each task record describes what happened (or would happen) when the task was answered by
each model::

    {"id": "q1", "small_correct": false, "frontier_correct": true, "small_confidence": 0.42,
     "small_latency_ms": 220, "frontier_latency_ms": 1400,
     "small_cost_usd": 0.0004, "frontier_cost_usd": 0.012}

Policies:

- ``small``: always use the small model.
- ``frontier``: always use the frontier model.
- ``cascade``: run the small model; if its confidence is below a threshold, escalate to the
  frontier model and pay for both.
- ``oracle``: pick the cheaper correct answer when one exists (an upper bound, not deployable).
"""
from __future__ import annotations

import json

REQUIRED = ("small_correct", "frontier_correct", "small_confidence")


class RouterError(ValueError):
    """Raised when task records are malformed."""


def _bool(value, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    raise RouterError(f"{label} must be a boolean")


def _float(value, label: str, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouterError(f"{label} must be a number")
    if value < 0:
        raise RouterError(f"{label} must not be negative")
    return float(value)


def parse_task(rec: dict, index: int = 0) -> dict:
    if not isinstance(rec, dict):
        raise RouterError(f"task {index}: record must be an object")
    for key in REQUIRED:
        if key not in rec:
            raise RouterError(f"task {index}: missing '{key}'")
    conf = rec["small_confidence"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        raise RouterError(f"task {index}: small_confidence must be between 0 and 1")
    return {
        "id": str(rec.get("id", f"task-{index + 1}")),
        "small_correct": _bool(rec["small_correct"], "small_correct"),
        "frontier_correct": _bool(rec["frontier_correct"], "frontier_correct"),
        "small_confidence": float(conf),
        "small_latency_ms": _float(rec.get("small_latency_ms"), "small_latency_ms"),
        "frontier_latency_ms": _float(rec.get("frontier_latency_ms"), "frontier_latency_ms"),
        "small_cost_usd": _float(rec.get("small_cost_usd"), "small_cost_usd"),
        "frontier_cost_usd": _float(rec.get("frontier_cost_usd"), "frontier_cost_usd"),
    }


def load_tasks(path: str) -> list[dict]:
    tasks = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RouterError(f"line {lineno}: invalid JSON: {exc.msg}") from None
            try:
                tasks.append(parse_task(rec, len(tasks)))
            except RouterError as exc:
                raise RouterError(f"line {lineno}: {exc}") from None
    if not tasks:
        raise RouterError("no tasks found")
    return tasks


def route_task(task: dict, policy: str, threshold: float = 0.5) -> dict:
    if policy == "small":
        return {"correct": task["small_correct"], "latency_ms": task["small_latency_ms"],
                "cost_usd": task["small_cost_usd"], "escalated": False, "model": "small"}
    if policy == "frontier":
        return {"correct": task["frontier_correct"], "latency_ms": task["frontier_latency_ms"],
                "cost_usd": task["frontier_cost_usd"], "escalated": False, "model": "frontier"}
    if policy == "cascade":
        if task["small_confidence"] >= threshold:
            return {"correct": task["small_correct"], "latency_ms": task["small_latency_ms"],
                    "cost_usd": task["small_cost_usd"], "escalated": False, "model": "small"}
        return {"correct": task["frontier_correct"],
                "latency_ms": task["small_latency_ms"] + task["frontier_latency_ms"],
                "cost_usd": task["small_cost_usd"] + task["frontier_cost_usd"],
                "escalated": True, "model": "frontier"}
    if policy == "oracle":
        options = []
        if task["small_correct"]:
            options.append(("small", task["small_latency_ms"], task["small_cost_usd"]))
        if task["frontier_correct"]:
            options.append(("frontier", task["frontier_latency_ms"], task["frontier_cost_usd"]))
        if options:
            model, lat, cost = min(options, key=lambda o: (o[2], o[1]))
            return {"correct": True, "latency_ms": lat, "cost_usd": cost, "escalated": False, "model": model}
        return {"correct": False, "latency_ms": task["small_latency_ms"], "cost_usd": task["small_cost_usd"],
                "escalated": False, "model": "small"}
    raise RouterError(f"unknown policy {policy!r}")


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    rank = max(1, int(-(-p * len(ordered) // 100)))
    return ordered[min(rank, len(ordered)) - 1]


def evaluate_policy(tasks: list[dict], policy: str, threshold: float = 0.5) -> dict:
    if not tasks:
        raise RouterError("no tasks to evaluate")
    outcomes = [route_task(t, policy, threshold) for t in tasks]
    n = len(tasks)
    lat = [o["latency_ms"] for o in outcomes]
    result = {
        "policy": policy if policy != "cascade" else f"cascade@{threshold:g}",
        "tasks": n,
        "accuracy": round(sum(o["correct"] for o in outcomes) / n, 4),
        "mean_latency_ms": round(sum(lat) / n, 3),
        "p95_latency_ms": round(_pct(lat, 95), 3),
        "mean_cost_usd": round(sum(o["cost_usd"] for o in outcomes) / n, 6),
        "total_cost_usd": round(sum(o["cost_usd"] for o in outcomes), 6),
        "escalation_rate": round(sum(o["escalated"] for o in outcomes) / n, 4),
    }
    if policy == "cascade":
        result["threshold"] = threshold
    return result


def candidate_thresholds(tasks: list[dict]) -> list[float]:
    confs = sorted({t["small_confidence"] for t in tasks})
    # threshold 0 sends everything to the small model; just above the max sends everything on
    return [0.0] + confs + [1.000001] if confs[-1] < 1 else [0.0] + confs


def sweep(tasks: list[dict], thresholds: list[float] | None = None) -> list[dict]:
    thresholds = candidate_thresholds(tasks) if thresholds is None else thresholds
    return [evaluate_policy(tasks, "cascade", t) for t in thresholds]


def auroc(tasks: list[dict]) -> float | None:
    """How well small-model confidence separates its correct answers from its wrong ones.

    Probability that a random correct answer has higher confidence than a random wrong one
    (ties count half). None when all answers are correct or all are wrong.
    """
    pos = [t["small_confidence"] for t in tasks if t["small_correct"]]
    neg = [t["small_confidence"] for t in tasks if not t["small_correct"]]
    if not pos or not neg:
        return None
    score = 0.0
    for p in pos:
        for q in neg:
            score += 1.0 if p > q else 0.5 if p == q else 0.0
    return round(score / (len(pos) * len(neg)), 4)


def select(tasks: list[dict], min_accuracy: float | None = None, max_latency_ms: float | None = None,
           max_cost_usd: float | None = None, objective: str = "cost") -> dict:
    """Pick the cheapest (or fastest) policy meeting the constraints."""
    if objective not in {"cost", "latency", "accuracy"}:
        raise RouterError("objective must be cost, latency, or accuracy")
    candidates = [evaluate_policy(tasks, "small"), evaluate_policy(tasks, "frontier")] + sweep(tasks)

    def ok(c: dict) -> bool:
        if min_accuracy is not None and c["accuracy"] < min_accuracy:
            return False
        if max_latency_ms is not None and c["mean_latency_ms"] > max_latency_ms:
            return False
        if max_cost_usd is not None and c["mean_cost_usd"] > max_cost_usd:
            return False
        return True

    feasible = [c for c in candidates if ok(c)]
    key = {"cost": lambda c: (c["mean_cost_usd"], c["mean_latency_ms"], -c["accuracy"]),
           "latency": lambda c: (c["mean_latency_ms"], c["mean_cost_usd"], -c["accuracy"]),
           "accuracy": lambda c: (-c["accuracy"], c["mean_cost_usd"], c["mean_latency_ms"])}[objective]
    best = min(feasible, key=key) if feasible else None
    return {
        "constraints": {"min_accuracy": min_accuracy, "max_latency_ms": max_latency_ms, "max_cost_usd": max_cost_usd},
        "objective": objective,
        "candidates": candidates,
        "feasible": len(feasible),
        "selected": best,
        "confidence_auroc": auroc(tasks),
    }
