# Evaluation protocol

| Scenario | Suites | Dimensions | Repeats | Objective evaluations |
|---|---|---|---:|---:|
| Continuous | BBOB F1–F24 | 20, 50, 100, 200, 500 | 20 | 10,000 |
| Continuous | CEC2020 F1–F10; CEC2026 F1–F29 | 10/20; 30 | 20 | 10,000 |
| Mixed-variable | MV-BBOB F1–F24; EOPCCV F1–F30 | 20/50/100/200/500; 10 | 20 | 10,000 |
| Expensive | Same BBOB and CEC suites as continuous | Same as continuous | 20 | 300 |

The run counts are 3,380 continuous, 3,000 mixed-variable, and 3,380 expensive. Seeds follow `20260609 + function_id * 100000 + repeat_id`. 

Standard optimization evaluates an initial population of 100 and 99 subsequent populations of 100. Expensive optimization evaluates an initial population of 100, then 40 batches of five. Its X2Y adapter restarts from the offline weights each round, trains for 50 updates, and uses 50 RBF augmentation points with weight 0.1. Candidate selection takes three points by predicted fitness and two by diversity.

The bundled policies are `checkpoints/continuous.pt` and `checkpoints/mixed.pt`. The expensive scenario uses the same continuous policy with the X2Y surrogate. To evaluate newly trained checkpoints, supply `--checkpoint` and, for expensive evaluation, `--surrogate`.

`result.json` records the scenario, benchmark, dimension, function, repeat, seed, evaluation count, final objective, and elapsed time. `trajectory.npz` contains evaluation counts, incumbent objectives, regret, generation minima, and the per-evaluation fitness values recorded by the benchmark wrapper.

To split a scenario across GPUs, launch commands with the same output directory and shard count, but distinct shard indices:

```bash
a2m-evaluate --scenario continuous --device cuda:0 --workers 8 --shards 2 --shard-index 0 --out results/continuous
a2m-evaluate --scenario continuous --device cuda:1 --workers 8 --shards 2 --shard-index 1 --out results/continuous
```

Run each command in a separate terminal. Summarize after all shards finish:

```bash
a2m-summarize --runs results/continuous --out results/continuous.csv
```

The CSV contains the mean and sample standard deviation of the final raw objective across repeats. For a custom repeat count, pass `--repeats` to the summary command.

Add `--baseline GTDE=path/to/gtde.csv` for W/L/T comparisons. Each baseline CSV must contain one row per matching `suite,dimension,function`, with a `mean` column. Lower means are wins; exact equality is a tie. Repeat `--baseline` for multiple methods. Counts are saved in a companion `*.wlt.json` file.
