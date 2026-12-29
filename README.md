# agent-router-lab

Zero-dependency Python library and CLI for simulating and evaluating hierarchical agent task routing between a small/fast model and a frontier model under accuracy, latency, and cost constraints.

## Policies

- `small`: always answer with the small model.
- `frontier`: always answer with the frontier model.
- `cascade`: run the small model first; if its confidence is below a threshold, escalate to the frontier model. An escalated task pays the latency and cost of both models.
- `oracle`: an upper bound that picks the cheaper correct model when one exists. It is not deployable.

## Features

- `evaluate` compares the four policies on accuracy, mean and p95 latency, mean and total cost, and escalation rate.
- `sweep` evaluates the cascade across confidence thresholds, by default every threshold where the routing changes.
- `select` picks the cheapest, fastest, or most accurate policy that satisfies `--min-accuracy`, `--max-latency-ms`, and `--max-cost-usd`.
- Reports the AUROC of the small model's confidence as a predictor of whether its answer is correct, which shows whether confidence is a useful escalation signal.

The example tasks are synthetic records generated with a fixed seed. They illustrate the analysis and are not measurements of any model.

## Input format

One task per line:

```json
{"id": "task-01", "small_correct": false, "frontier_correct": true, "small_confidence": 0.42, "small_latency_ms": 220, "frontier_latency_ms": 1400, "small_cost_usd": 0.0004, "frontier_cost_usd": 0.012}
```

## Install

```bash
pip install -e .
```

## CLI

```bash
python -m agent_router_lab evaluate examples/tasks.jsonl --threshold 0.6
python -m agent_router_lab sweep examples/tasks.jsonl
python -m agent_router_lab select examples/tasks.jsonl --min-accuracy 0.75
python -m agent_router_lab select examples/tasks.jsonl --max-cost-usd 0.004 --objective accuracy
```

`select` exits with status 1 when no policy satisfies the constraints. Malformed input exits with status 2.

## Example output

```
Agent routing policies (24 tasks)
  policy           accuracy    mean_lat     p95_lat    mean_cost  escalate
  small               0.500       223.8       298.0     0.000379     0.000
  frontier            0.750      1533.0      1829.0     0.012059     0.000
  cascade@0.6         0.750       907.3      2085.0     0.006333     0.458
  oracle              0.833       655.1      1727.0     0.004701     0.000

  small-model confidence AUROC: 0.962
```

```
Policy selection
  constraints: min_accuracy=0.75
  objective  : cost
  feasible   : 15 of 26

  policy           accuracy    mean_lat     p95_lat    mean_cost  escalate
  cascade@0.58        0.750       763.2      1983.0     0.005070     0.375
```

## Tests

```bash
pytest
```

## License

MIT
