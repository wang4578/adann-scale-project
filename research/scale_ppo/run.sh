#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/adaptiveNN-scale/.env/bin/python"
export CUDA_VISIBLE_DEVICES="$1"
if [[ "$2" == smoke ]]; then
    "$py" -u test_scale.py
    "$py" -u scale_ppo.py --smoke --out smoke --seed 73
else
    "$py" -u scale_ppo.py --out full --seed "$2"
fi
