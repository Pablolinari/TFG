"""Lanza `train.py` y guarda los resultados de la ejecución.

Ejecuta `train.main()` con los parámetros indicados (por defecto, los de
`train.py`) y escribe un JSON en `outputs/` con nombre
`<modelo>_<epochs>ep_<dataset>_<fecha>.json` que contiene: modelo, dataset,
parámetros, resultados (métricas por época, finales e informe de
clasificación) y tiempo total.

Uso (desde `codigo/`):
    uv run src/run.py
    uv run src/run.py --epochs 20 --lr 3e-4 --batch-size 32
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import train

OUTPUT_DIR = Path(__file__).parents[1] / "outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--epochs", type=int, default=train.EPOCHS)
    p.add_argument("--batch-size", type=int, default=train.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=train.LR)
    p.add_argument("--seed", type=int, default=train.SEED)
    p.add_argument("--csv", type=Path, default=train.CSV, help="CSV de metadatos")
    p.add_argument("--img-dir", type=Path, default=train.IMG_DIR)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # train.py lee sus parámetros de constantes de módulo: se sobrescriben aquí
    train.EPOCHS = args.epochs
    train.BATCH_SIZE = args.batch_size
    train.LR = args.lr
    train.SEED = args.seed
    train.CSV = args.csv
    train.IMG_DIR = args.img_dir

    dataset = args.csv.parent.name  # p. ej. data/HAM10000/metadata.csv -> HAM10000
    params = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "csv": str(args.csv),
        "img_dir": str(args.img_dir),
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss (ponderada por clase)",
    }

    inicio = datetime.now()
    t0 = time.perf_counter()
    resultados = train.main()
    total_s = time.perf_counter() - t0

    salida = {
        "modelo": train.MODEL_NAME,
        "dataset": dataset,
        "fecha_inicio": inicio.isoformat(timespec="seconds"),
        "tiempo_total_s": round(total_s, 2),
        "tiempo_total": time.strftime("%H:%M:%S", time.gmtime(total_s)),
        "parametros": params,
        "resultados": resultados,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fecha = inicio.strftime("%Y-%m-%d_%H-%M-%S")
    fichero = args.output_dir / (
        f"{train.MODEL_NAME}_{args.epochs}ep_{dataset}_{fecha}.json"
    )
    fichero.write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    print(f"Resultados guardados en {fichero} (tiempo total {salida['tiempo_total']})")


if __name__ == "__main__":
    main()
