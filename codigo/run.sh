#!/usr/bin/env bash
# Entrena train_balanced.py con los dos modelos sobre los dos datasets,
# 15 epocas y backbone congelado.
set -euo pipefail

cd "$(dirname "$0")"

for dataset in HAM10000 ODIR5K; do
    for model in resnet efficientnet; do
        echo "===== $model / $dataset ====="
        uv run src/train_balanced.py \
            --model "$model" \
            --dataset "$dataset" \
            --epochs 30 \
            --freeze-backbone
    done
done
