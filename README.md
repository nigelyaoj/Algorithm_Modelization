# A2M

A2M learns population updates for continuous, mixed-variable, and expensive optimization. The package includes pretrained models, training code, and benchmark evaluation.

## Installation

From this directory:

```bash
python -m pip install -e .
```

For GPU execution, install a CUDA-enabled PyTorch build. CPU evaluation is available with `--device cpu`.

## Evaluation

Run a single continuous problem:

```bash
a2m-evaluate --scenario continuous --suites bbob \
  --dimensions 20 --functions 1 --repeats 0 \
  --device cuda:0 --out results/example
```

Run the full benchmark suites:

```bash
a2m-evaluate --scenario continuous --device cuda:0 --workers 8 --out results/continuous
a2m-evaluate --scenario mixed --device cuda:0 --workers 8 --out results/mixed
a2m-evaluate --scenario expensive --device cuda:0 --workers 8 --out results/expensive
```

The included checkpoints are loaded automatically. Repeating a command skips completed runs. Use a separate output directory for each configuration.

```bash
a2m-summarize --runs results/continuous --out results/continuous.csv
```

See [Evaluation](docs/evaluation.md) for budgets, parallel execution, and baseline comparisons.

## Training

Training has two stages: supervised learning from teacher trajectories, followed by online optimization. Expensive optimization uses the continuous policy and a separately trained X2Y surrogate.

[Training](docs/training.md) lists the commands in order. Parameters are in `configs/`; dataset paths and device counts are command-line arguments. Training trajectories are not bundled. Evaluation benchmark data are included.

## Code

| Location | Contents |
|---|---|
| `src/a2m/policy/` | State encoding, population update, crossover |
| `src/a2m/history/` | Attention layers and trajectory formats |
| `src/a2m/surrogate/` | Fitness prediction and online adaptation |
| `src/a2m/training/` | Supervised, online, and surrogate training |
| `src/a2m/datasets/` | Trajectory collection and dataset preparation |
| `src/a2m/data/`, `problems/`, `teachers/` | Data loading, training functions, teacher optimizers |
| `src/a2m/evaluation/` | Benchmark evaluation and result summaries |
| `configs/` | Training parameters |
| `checkpoints/` | Pretrained model weights |

The main policy is `src/a2m/policy/history_mutation.py`. It aligns the population history, encodes its states, predicts mixing weights, and creates candidates.

```python
import torch
from a2m.model import load_policy

model = load_policy("checkpoints/continuous.pt", device="cpu")
history_x = torch.randn(1, 5, 100, 20)
history_y = history_x.square().sum(dim=-1)

with torch.inference_mode():
    candidates = model(history_x=history_x, history_y=history_y)["candidate_x"]
```

Inputs have shapes `[batch, history, population, dimension]` and `[batch, history, population]`. The candidate population has shape `[batch, population, dimension]`. Historical rows must follow the same individual alignment; the evaluation runner maintains this alignment after selection.
