# Training

## Continuous policy

Generate the three-teacher corpus:

```bash
a2m-generate --scenario continuous --out work/data/continuous --workers 24
```

This collects GTDE150, GP-LogEI-GA, and Projected-Lion trajectories for TF1–TF5, dimensions 20/50/100/200, and 108 shifted tasks per function–dimension pair. The resulting corpus has 6,480 trajectories and 615,600 windows of history length five. The nominal train and validation task groups are merged into `snapshot/all_train_manifest.json`.

Train the supervised model, then the online policy:

```bash
a2m-train --scenario continuous --stage pretrain \
  --manifest work/data/continuous/snapshot/all_train_manifest.json \
  --out work/training/continuous/pretrain --gpus 4 --memory-efficient

a2m-train --scenario continuous --stage online \
  --initialize work/training/continuous/pretrain/last.pt \
  --out work/training/continuous/online --gpus 8
```

## Mixed-variable policy

```bash
a2m-generate --scenario mixed --out work/data/mixed --workers 24

a2m-train --scenario mixed --stage pretrain \
  --manifest work/data/mixed/snapshot/all_train_manifest.json \
  --out work/training/mixed/pretrain --gpus 4 --memory-efficient

a2m-train --scenario mixed --stage online \
  --initialize work/training/mixed/pretrain/last.pt \
  --out work/training/mixed/online --gpus 8
```


## X2Y surrogate

The expensive scenario reuses the frozen continuous policy. Train the surrogate separately.

Generate the additional D500 GTDE data, then combine its manifest with the continuous teacher corpus:

```bash
a2m-generate --scenario surrogate --out work/data/d500 --workers 24

a2m-build-manifest \
  --low-manifest work/data/continuous/snapshot/all_train_manifest.json \
  --d500-manifest work/data/d500/snapshot/train_manifest.json \
  --out work/data/surrogate_manifest.json

a2m-train --scenario expensive --stage surrogate \
  --manifest work/data/surrogate_manifest.json \
  --out work/training/surrogate --gpus 1
```