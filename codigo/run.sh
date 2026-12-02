#!/usr/bin/env bash
# Lanza los entrenamientos de src/train.py:
#   1) Todos los modelos x todos los datasets, balanceados (--balance loss),
#      con backbone congelado y sin congelar (fine-tuning).
#   2) Baseline sin balancear: resnet en cada dataset, congelado y sin congelar.
set -euo pipefail

cd "$(dirname "$0")"

DATASETS=(HAM10000 ODIR5K)
MODELS=(resnet efficientnet)
FREEZE_FLAGS=(--freeze-backbone --no-freeze-backbone)
BALANCE=loss
EPOCHS=30
LR_FROZEN=1e-3
LR_FT=1e-4

train() {
    local lr="$LR_FROZEN"
    [[ " $* " == *" --no-freeze-backbone "* ]] && lr="$LR_FT"
    echo "===== lr=$lr $* ====="
    uv run src/train.py --epochs "$EPOCHS" --lr "$lr" "$@"
}

# 1) Todo balanceado: modelos x datasets x (congelado / sin congelar)
for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
        for freeze in "${FREEZE_FLAGS[@]}"; do
            train --model "$model" --dataset "$dataset" --balance "$BALANCE" "$freeze"
        done
    done
done

# 2) Sin balancear: resnet en cada dataset, congelado y sin congelar
for dataset in "${DATASETS[@]}"; do
    for freeze in "${FREEZE_FLAGS[@]}"; do
        train --model resnet --dataset "$dataset" --balance none "$freeze"
    done
done
