"""
Entrena todas las combinaciones de modelo y dataset (resnet18 y efficientnet_b0
sobre ODIR5K y HAM10000). Cada combinacion es igual que ejecutar train.py una
vez: su propia carpeta en results/runs/ con el .pt, history.csv y
test_metrics.json.
"""

from datetime import datetime
import json
from pathlib import Path
import random
import traceback

import numpy as np
from torch.utils.data import DataLoader
import torch
from data import DATASETS, MedImageDataset
from model import build_efficientNet, build_resnet18

## se reutilizan las funciones y los hiperparametros de train.py, asi si se
# cambian alli tambien cambian aqui
from train import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    LR,
    NON_SCALAR,
    SEED,
    append_history,
    evaluate,
    print_evaluation,
    scalars,
    train_one_epoch,
)

MODELS = {
    "resnet18": build_resnet18,
    "efficientnet_b0": build_efficientNet,
}
DATASET_NAMES = ["ODIR5K", "HAM10000"]

ROOT = Path(__file__).parents[1]


def run(model_name, dataset):
    """Una ejecucion completa, igual que el main() de train.py"""
    data_cfg = DATASETS[dataset]
    csv_dir = ROOT / data_cfg["csv_dir"]
    img_dir = ROOT / data_cfg["img_dir"]
    get_transforms = data_cfg["transforms"]
    run_dir = (
        ROOT
        / "results"
        / "runs"
        / f"{datetime.now():%Y%m%d-%H%M%S}_{model_name}_{dataset}"
    )
    checkpoint = run_dir / f"best_{model_name}_{dataset}.pt"
    history = run_dir / "history.csv"

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    trainds = MedImageDataset(
        csv_dir / "train.csv",
        img_dir,
        transform=get_transforms(train=True),
    )
    testds = MedImageDataset(
        csv_dir / "test.csv",
        img_dir,
        transform=get_transforms(train=False),
        classes=trainds.classes,
    )
    valds = MedImageDataset(
        csv_dir / "val.csv",
        img_dir,
        transform=get_transforms(train=False),
        classes=trainds.classes,
    )

    classes = trainds.classes
    trainloader = DataLoader(
        trainds, num_workers=4, batch_size=BATCH_SIZE, shuffle=True
    )
    valloader = DataLoader(valds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)
    testloader = DataLoader(testds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)

    model = MODELS[model_name](len(classes), freeze_backbone=True)
    model = model.to(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss(weight=trainds.class_weights().to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_f1 = -1.0
    best_epoch = -1
    run_dir.mkdir(parents=True, exist_ok=True)

    for i in range(EPOCHS):
        train_m = train_one_epoch(
            model, trainloader, loss_fn, optimizer, DEVICE, classes
        )
        evaluation = evaluate(model, valloader, loss_fn, DEVICE, classes)

        print(f"----- [{model_name} / {dataset}] epoch {i} -----")
        print(f"train loss : {train_m['loss']}")
        print_evaluation(evaluation)

        append_history(
            history,
            {
                "epoch": i,
                "lr": optimizer.param_groups[0]["lr"],
                **scalars(train_m, "train"),
                **scalars(evaluation, "val"),
            },
        )

        if evaluation["f1_macro"] > best_f1:
            best_f1 = evaluation["f1_macro"]
            best_epoch = i
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes}, checkpoint
            )
            print(f"mejor modelo guardado (f1 {best_f1})")

    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE)["state_dict"])
    evaluation = evaluate(model, testloader, loss_fn, DEVICE, classes)
    print(f"----- [{model_name} / {dataset}] test (mejor modelo) -----")
    print_evaluation(evaluation)

    test_out = {
        "config": {
            "model": model_name,
            "dataset": dataset,
            "epochs": EPOCHS,
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "device": DEVICE,
            "classes": list(classes),
            "n_train": len(trainds),
            "n_val": len(valds),
            "n_test": len(testds),
        },
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_f1),
        **{k: float(v) for k, v in evaluation.items() if k not in NON_SCALAR},
        "confusion": evaluation["confusion"].tolist(),
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(test_out, indent=2))
    print(f"resultados guardados en {run_dir}")


def main():
    failed = []
    for dataset in DATASET_NAMES:
        for model_name in MODELS:
            print(f"\n========== {model_name} sobre {dataset} ==========")
            ## si una ejecucion falla se sigue con las demas, como si fueran
            # cuatro ejecuciones separadas de train.py
            try:
                run(model_name, dataset)
            except Exception:
                traceback.print_exc()
                failed.append(f"{model_name} / {dataset}")
            ## libero la memoria de la gpu antes de la siguiente
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n========== resumen ==========")
    if failed:
        print("fallaron: " + ", ".join(failed))
    else:
        print("las 4 ejecuciones terminaron bien")


if __name__ == "__main__":
    main()
