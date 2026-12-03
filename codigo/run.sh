#!/usr/bin/env bash
# Lanza los entrenamientos de src/train.py con el backbone SIN congelar
# (fine-tuning de la red entera), recorriendo todas las combinaciones de
#   datasets x modelos x tecnica de balanceo.
set -euo pipefail

cd "$(dirname "$0")"

DATASETS=(HAM10000 ODIR5K)
MODELS=(resnet efficientnet)
BALANCES=(none loss sampler focal)
EPOCHS=30
LR=1e-4

for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
        for balance in "${BALANCES[@]}"; do
            echo "===== dataset=$dataset model=$model balance=$balance lr=$LR ====="
            uv run src/train.py \
                --epochs "$EPOCHS" --lr "$LR" \
                --model "$model" --dataset "$dataset" --balance "$balance" \
                --no-freeze-backbone
        done
    done
done
