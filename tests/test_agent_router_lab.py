import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_router_lab import RouterError, auroc, evaluate_policy, load_tasks, parse_task, route_task, select, sweep

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "examples" / "tasks.jsonl"


def task(sc=True, fc=True, conf=0.9, sl=200, fl=1000, scost=0.001, fcost=0.01, id="t"):
    return parse_task({"id": id, "small_correct": sc, "frontier_correct": fc, "small_confidence": conf,
                       "small_latency_ms": sl, "frontier_latency_ms": fl,
                       "small_cost_usd": scost, "frontier_cost_usd": fcost})


def test_small_and_frontier_policies():
    t = task(sc=False, fc=True)
    assert route_task(t, "small")["correct"] is False
    assert route_task(t, "frontier")["correct"] is True
    assert route_task(t, "frontier")["latency_ms"] == 1000


def test_cascade_keeps_confident_small_answer():
    t = task(sc=True, fc=False, conf=0.8)
    out = route_task(t, "cascade", 0.5)
    assert out["model"] == "small" and out["correct"] is True and not out["escalated"]


def test_cascade_escalation_pays_for_both_models():
    t = task(sc=False, fc=True, conf=0.3)
    out = route_task(t, "cascade", 0.5)
    assert out["escalated"] and out["correct"] is True
    assert out["latency_ms"] == 1200
    assert out["cost_usd"] == pytest.approx(0.011)


def test_threshold_boundary_is_inclusive():
    t = task(conf=0.5)
    assert not route_task(t, "cascade", 0.5)["escalated"]
    assert route_task(t, "cascade", 0.5001)["escalated"]


def test_oracle_prefers_cheaper_correct_model():
    out = route_task(task(sc=True, fc=True), "oracle")
    assert out["model"] == "small" and out["correct"]
    out = route_task(task(sc=False, fc=True), "oracle")
    assert out["model"] == "frontier" and out["correct"]
    out = route_task(task(sc=False, fc=False), "oracle")
    assert out["correct"] is False


def test_evaluate_policy_rates():
    tasks = [task(sc=True, conf=0.9), task(sc=False, fc=True, conf=0.2), task(sc=False, fc=False, conf=0.1)]
    r = evaluate_policy(tasks, "cascade", 0.5)
    assert r["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["escalation_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert evaluate_policy(tasks, "small")["accuracy"] == pytest.approx(1 / 3, abs=1e-4)


def test_sweep_endpoints_match_small_and_escalated():
    tasks = load_tasks(str(TASKS))
    rows = sweep(tasks)
    assert rows[0]["accuracy"] == evaluate_policy(tasks, "small")["accuracy"]
    assert rows[-1]["escalation_rate"] == 1.0
    assert rows[-1]["accuracy"] == evaluate_policy(tasks, "frontier")["accuracy"]


def test_auroc_perfect_and_undefined():
    tasks = [task(sc=True, conf=0.9), task(sc=True, conf=0.8), task(sc=False, conf=0.2)]
    assert auroc(tasks) == 1.0
    assert auroc([task(sc=True), task(sc=True)]) is None


def test_select_meets_accuracy_constraint_at_lowest_cost():
    tasks = load_tasks(str(TASKS))
    r = select(tasks, min_accuracy=0.75)
    sel = r["selected"]
    assert sel is not None and sel["accuracy"] >= 0.75
    feasible = [c for c in r["candidates"] if c["accuracy"] >= 0.75]
    assert sel["mean_cost_usd"] == min(c["mean_cost_usd"] for c in feasible)


def test_select_returns_none_when_infeasible():
    r = select([task(sc=False, fc=False)], min_accuracy=0.5)
    assert r["selected"] is None and r["feasible"] == 0


def test_select_latency_constraint():
    tasks = load_tasks(str(TASKS))
    r = select(tasks, max_latency_ms=300)
    assert r["selected"] is not None and r["selected"]["mean_latency_ms"] <= 300


def test_invalid_records_raise(tmp_path):
    with pytest.raises(RouterError):
        parse_task({"small_correct": True, "frontier_correct": True, "small_confidence": 1.5})
    with pytest.raises(RouterError):
        parse_task({"small_correct": True})
    p = tmp_path / "empty.jsonl"
    p.write_text("\n")
    with pytest.raises(RouterError):
        load_tasks(str(p))


def test_unknown_policy_raises():
    with pytest.raises(RouterError):
        route_task(task(), "random")


def run_cli(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.run([sys.executable, "-m", "agent_router_lab", *args], capture_output=True, text=True, cwd=ROOT, env=env)


def test_cli_evaluate_and_sweep():
    r = run_cli("evaluate", "examples/tasks.jsonl")
    assert r.returncode == 0, r.stderr
    assert "cascade@0.5" in r.stdout
    j = json.loads(run_cli("sweep", "examples/tasks.jsonl", "--thresholds", "0,0.5,1", "--format", "json").stdout)
    assert len(j) == 3


def test_cli_select_exit_codes():
    assert run_cli("select", "examples/tasks.jsonl", "--min-accuracy", "0.75").returncode == 0
    assert run_cli("select", "examples/tasks.jsonl", "--min-accuracy", "0.99").returncode == 1
    assert run_cli("evaluate", "missing.jsonl").returncode == 2
