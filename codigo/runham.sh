#!/usr/bin/env bash
# Lanza src/train.py sobre HAM10000 con todas las combinaciones de opciones:
#   modelos      : resnet, efficientnet
#   backbone     : congelado (--freeze-backbone) y fine-tuning (--no-freeze-backbone)
#   balanceo     : none
#                  loss    con power 1.0 y 0.5
#                  sampler con power 1.0 y 0.5
#                  focal   con power 0, 0.5, 1.0  x  gamma 1, 2
# Total: 2 modelos x 2 backbone x 11 balanceos = 44 entrenamientos.
#
# Uso: ./runham.sh
set -euo pipefail

cd "$(dirname "$0")"

DATASET=HAM10000
MODELS=(resnet efficientnet)
FREEZE_FLAGS=(--freeze-backbone --no-freeze-backbone)
POWERS=(1.0 0.5)
FOCAL_POWERS=(0 0.5 1.0)
GAMMAS=(1 2)
EPOCHS=30
LR_FROZEN=1e-3
LR_FT=1e-4

train() {
    local lr="$LR_FROZEN"
    [[ " $* " == *" --no-freeze-backbone "* ]] && lr="$LR_FT"
    echo "===== lr=$lr $* ====="
    uv run src/train.py --dataset "$DATASET" --epochs "$EPOCHS" --lr "$lr" "$@"
}

for model in "${MODELS[@]}"; do
    for freeze in "${FREEZE_FLAGS[@]}"; do
        # Sin balancear
        train --model "$model" "$freeze" --balance none

        # Pesos en la loss y sampler, con balanceo fuerte (1.0) y suave (0.5)
        for balance in loss sampler; do
            for power in "${POWERS[@]}"; do
                train --model "$model" "$freeze" --balance "$balance" --power "$power"
            done
        done

        # Focal loss: power 0 = sin pesos de clase
        for power in "${FOCAL_POWERS[@]}"; do
            for gamma in "${GAMMAS[@]}"; do
                train --model "$model" "$freeze" --balance focal \
                    --power "$power" --gamma "$gamma"
            done
        done
    done
done
