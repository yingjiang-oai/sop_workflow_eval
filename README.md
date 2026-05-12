# SOP Workflow Eval

Synthetic benchmark for measuring how reliably models execute long customer-support SOP workflows.

The benchmark generates deterministic branching workflows, compiles them into prompts, runs models
with mock tools, and scores exact ordered execution against ground-truth traces from the same graph.

## What It Tests

The core question is:

> How many internal workflow steps can a model execute reliably before exact instruction-following
> starts to break?

The generated workflows simulate production-style customer support procedures:

- long sequential paths from 5 to 200 executed steps
- configurable decision-tree depth and branching factor
- text decisions from the customer message
- tool-output decisions from deterministic mock tool results
- a large named-tool surface, usually 40 to 100 tools
- terminal actions such as loading a template and resolving the case

## Repository Layout

- `workflow_evals/` - workflow DSL, generators, compiler, runner, scorer, summary, and visualization code
- `run_workflow_eval.py` - CLI for mock or live model sweeps
- `generate_workflow_routines.py` - dumps generated prompts, cases, and ground truths
- `visualize_workflow_eval.py` - builds a self-contained interactive HTML report from `summary.csv`
- `tests/` - unit and smoke tests for generation, scoring, runner behavior, and visualization

Generated artifacts are intentionally not checked in. Use the commands below to recreate routines,
run results, and reports.

## Setup

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install pytest ruff
```

For live OpenAI runs, set:

```bash
export OPENAI_API_KEY=...
```

## Run Tests

```bash
ruff check run_workflow_eval.py generate_workflow_routines.py visualize_workflow_eval.py workflow_evals tests
pytest -q
```

## Generate Prompt / Case Artifacts

```bash
python3 generate_workflow_routines.py \
  --output-dir routines/configurable_tree_tools80_tree8_branch4_mixed
```

This creates:

- `manifest.json`
- `prompts/depth_005.md` through `prompts/depth_200.md`
- `cases/depth_005.jsonl` through `cases/depth_200.jsonl`

Each JSONL case includes the full model prompt, input message, mock tool outputs, branch choices,
expected trace, and expected terminal action.

## Run A Mock Smoke Test

```bash
python3 run_workflow_eval.py \
  --workflow-family configurable_tree \
  --tool-count 80 \
  --branch-source mixed \
  --tree-depth 8 \
  --max-branching-factor 4 \
  --depths 5,20,100,200 \
  --models mock-model \
  --reasoning-efforts none \
  --repetitions 1 \
  --max-cases-per-depth 1 \
  --mock-runner \
  --output-dir workflow_eval_results/mock_smoke
```

## Run A Live Sweep

```bash
python3 run_workflow_eval.py \
  --workflow-family configurable_tree \
  --tool-count 80 \
  --branch-source mixed \
  --tree-depth 8 \
  --max-branching-factor 4 \
  --depth-start 5 \
  --depth-end 150 \
  --depth-step 5 \
  --models gpt-5.4,gpt-5.4-mini,gpt-5.4-nano,gpt-5.2,gpt-4o,gpt-4o-mini,gpt-4.1,gpt-4.1-mini \
  --reasoning-efforts none,low,medium,high \
  --effort-policy auto \
  --repetitions 3 \
  --max-cases-per-depth 1 \
  --parallelism 16 \
  --output-dir workflow_eval_results/full_model_sweep_configurable_tree
```

`--effort-policy auto` runs reasoning efforts for reasoning-capable models and keeps 4.x models on
`none`.

## Build The HTML Report

```bash
python3 visualize_workflow_eval.py \
  --summary-csv workflow_eval_results/full_model_sweep_configurable_tree/summary.csv \
  --window-depths 9 \
  --max-depth 150 \
  --output workflow_eval_results/full_model_sweep_configurable_tree/workflow_reliability_report.html
```

The report is self-contained HTML with no external plotting dependencies.

## Scoring

Primary metric: exact ordered trace match.

Each run stores:

- expected and actual tool/action traces
- first divergence index
- correct prefix length
- terminal outcome match
- latency and token usage when available

Aggregates include pass rate, median/p95 correct prefix length, first observed failure depth, and
common divergence type.
