#!/usr/bin/env bash
# Lanza src/train.py sobre HAM10000 con el backbone SIN congelar
# (--no-freeze-backbone), balanceo suave (power 0.5) y gamma 2 en la focal:
#   modelos  : resnet, efficientnet
#   balanceo : none, loss, sampler, focal
# Total: 2 modelos x 4 balanceos = 8 entrenamientos.
#
# Uso: ./runham.sh
set -euo pipefail

cd "$(dirname "$0")"

DATASET=HAM10000
MODELS=(resnet efficientnet)
BALANCES=(none loss sampler focal)
POWER=0.5
GAMMA=2
EPOCHS=30
LR=1e-4

for model in "${MODELS[@]}"; do
    for balance in "${BALANCES[@]}"; do
        echo "===== model=$model balance=$balance power=$POWER gamma=$GAMMA lr=$LR ====="
        uv run src/train.py --dataset "$DATASET" --epochs "$EPOCHS" --lr "$LR" \
            --no-freeze-backbone --model "$model" --balance "$balance" \
            --power "$POWER" --gamma "$GAMMA"
    done
done
