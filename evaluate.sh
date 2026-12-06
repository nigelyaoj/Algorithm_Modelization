# conda create -n a2m python=3.12 -y
# conda activate a2m

# python -m pip install --upgrade pip
# python -m pip install numpy==1.26.4 scipy==1.16.2
# python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# python -m pip install -e .
#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results

(
    a2m-evaluate --scenario continuous --device cuda:0 --workers 12 --threads 1 --out results/continuous
    a2m-summarize --runs results/continuous --out results/continuous.csv
    a2m-evaluate --scenario mixed --device cuda:0 --workers 12 --threads 1 --out results/mixed
    a2m-summarize --runs results/mixed --out results/mixed.csv
) > results/continuous_mixed.log 2>&1 &
standard_pid=$!

(
    a2m-evaluate --scenario expensive --device cuda:1 --workers 16 --threads 1 --out results/expensive
    a2m-summarize --runs results/expensive --out results/expensive.csv
) > results/expensive.log 2>&1 &
expensive_pid=$!

status=0
wait "$standard_pid" || status=1
wait "$expensive_pid" || status=1
exit "$status"
