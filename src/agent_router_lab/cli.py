"""Command-line interface for agent-router-lab."""
from __future__ import annotations

import argparse
import json
import sys

from .core import RouterError, auroc, evaluate_policy, load_tasks, select, sweep


def _row(c: dict) -> str:
    return (f"  {c['policy']:<16}{c['accuracy']:>9.3f}{c['mean_latency_ms']:>12.1f}{c['p95_latency_ms']:>12.1f}"
            f"{c['mean_cost_usd']:>13.6f}{c['escalation_rate']:>10.3f}")


HEADER = f"  {'policy':<16}{'accuracy':>9}{'mean_lat':>12}{'p95_lat':>12}{'mean_cost':>13}{'escalate':>10}"


def render_evaluate(tasks: list[dict], threshold: float) -> str:
    lines = [f"Agent routing policies ({len(tasks)} tasks)", HEADER]
    for policy in ("small", "frontier"):
        lines.append(_row(evaluate_policy(tasks, policy)))
    lines.append(_row(evaluate_policy(tasks, "cascade", threshold)))
    lines.append(_row(evaluate_policy(tasks, "oracle")))
    a = auroc(tasks)
    lines += ["", f"  small-model confidence AUROC: {'- ' if a is None else f'{a:.3f}'}".rstrip()]
    return "\n".join(lines)


def render_sweep(rows: list[dict]) -> str:
    lines = ["Cascade threshold sweep", HEADER]
    lines += [_row(r) for r in rows]
    return "\n".join(lines)


def render_select(result: dict) -> str:
    c = result["constraints"]
    lines = ["Policy selection",
             "  constraints: " + ", ".join(f"{k}={v}" for k, v in c.items() if v is not None),
             f"  objective  : {result['objective']}",
             f"  feasible   : {result['feasible']} of {len(result['candidates'])}", ""]
    sel = result["selected"]
    if sel is None:
        lines.append("  no policy satisfies the constraints")
    else:
        lines += [HEADER, _row(sel)]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-router-lab",
                                description="Simulate and evaluate routing between small and frontier models.")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evaluate", help="compare small, frontier, cascade, and oracle policies")
    e.add_argument("path")
    e.add_argument("--threshold", type=float, default=0.5)
    e.add_argument("--format", choices=["text", "json"], default="text")
    s = sub.add_parser("sweep", help="evaluate the cascade policy across confidence thresholds")
    s.add_argument("path")
    s.add_argument("--thresholds", help="comma-separated thresholds (default: derived from the data)")
    s.add_argument("--format", choices=["text", "json"], default="text")
    c = sub.add_parser("select", help="choose a policy under accuracy, latency, and cost constraints")
    c.add_argument("path")
    c.add_argument("--min-accuracy", type=float)
    c.add_argument("--max-latency-ms", type=float)
    c.add_argument("--max-cost-usd", type=float)
    c.add_argument("--objective", choices=["cost", "latency", "accuracy"], default="cost")
    c.add_argument("--format", choices=["text", "json"], default="text")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        tasks = load_tasks(args.path)
        if args.command == "evaluate":
            if args.format == "json":
                out = {"policies": [evaluate_policy(tasks, p) for p in ("small", "frontier")]
                       + [evaluate_policy(tasks, "cascade", args.threshold), evaluate_policy(tasks, "oracle")],
                       "confidence_auroc": auroc(tasks)}
                print(json.dumps(out, indent=2))
            else:
                print(render_evaluate(tasks, args.threshold))
            return 0
        if args.command == "sweep":
            thresholds = None
            if args.thresholds:
                try:
                    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
                except ValueError:
                    raise RouterError("--thresholds must be comma-separated numbers") from None
            rows = sweep(tasks, thresholds)
            print(json.dumps(rows, indent=2) if args.format == "json" else render_sweep(rows))
            return 0
        result = select(tasks, args.min_accuracy, args.max_latency_ms, args.max_cost_usd, args.objective)
        print(json.dumps(result, indent=2) if args.format == "json" else render_select(result))
        return 0 if result["selected"] is not None else 1
    except (OSError, RouterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
