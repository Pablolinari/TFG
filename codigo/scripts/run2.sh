#!/usr/bin/env bash
# Lanza los entrenamientos de src/train.py para UN solo modelo en HAM10000,
# siempre con el backbone sin congelar (fine-tuning), con cada balanceo:
#   - none (sin balancear), loss (pesos en la loss), sampler (loader)
# y, al final, loss y sampler con --power 0.5 (balanceo suave).
#
# Uso: ./run2.sh [resnet|efficientnet]   (por defecto: resnet)
set -euo pipefail

cd "$(dirname "$0")"

MODEL="${1:-resnet}"
DATASETS=(HAM10000)
BALANCES=(none loss sampler)
EPOCHS=20
LR=1e-4

train() {
    echo "===== lr=$LR $* ====="
    uv run src/train.py --epochs "$EPOCHS" --lr "$LR" --no-freeze-backbone "$@"
}

for dataset in "${DATASETS[@]}"; do
    for balance in "${BALANCES[@]}"; do
        train --model "$MODEL" --dataset "$dataset" --balance "$balance"
    done
done

# Balanceo suave (--power 0.5, raiz cuadrada): loss y sampler
POWER_SOFT=0.5
for dataset in "${DATASETS[@]}"; do
    for balance in loss sampler; do
        train --model "$MODEL" --dataset "$dataset" --balance "$balance" \
            --power "$POWER_SOFT"
    done
done
