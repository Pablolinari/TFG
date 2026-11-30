import csv
from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch.utils.data import DataLoader
import torch
from data import DATASETS, MedImageDataset
from model import build_resnet18, build_efficientNet


def compute_metrics(ytrue, ypred, classes):
    labels = list(range(len(classes)))
    metrics = {
        "accuracy": float(accuracy_score(ytrue, ypred)),
        "balanced_acc": float(balanced_accuracy_score(ytrue, ypred)),
        "f1_macro": float(f1_score(ytrue, ypred, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(ytrue, ypred, average="weighted", zero_division=0)
        ),
    }
    ## metricas por clase

    recalls = recall_score(ytrue, ypred, labels=labels, average=None, zero_division=0)
    f1s = f1_score(ytrue, ypred, labels=labels, average=None, zero_division=0)
    for c, r, f in zip(classes, recalls, f1s):
        metrics[f"recall_{c}"] = float(r)
        metrics[f"f1_{c}"] = float(f)
    return metrics


def train_one_epoch(model, loader, loss_fn, optimizer, device, classes):
    acumulated_loss = 0.0
    allpreds, alllabels = [], []
    model.train(True)
    for image, label in loader:
        image, label = image.to(device), label.to(device)

        optimizer.zero_grad()

        pred = model(image)

        loss = loss_fn(pred, label)
        loss.backward()

        optimizer.step()

        acumulated_loss += loss.item()
        allpreds.append(pred.argmax(dim=1).detach().cpu())
        alllabels.append(label.cpu())

    ypred = torch.cat(allpreds).numpy()
    ytrue = torch.cat(alllabels).numpy()
    return {
        "loss": acumulated_loss / len(loader),
        **compute_metrics(ytrue, ypred, classes),
    }


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, classes):
    model.eval()
    acumulated_loss = 0
    allpreds, alllabels = [], []

    for image, label in loader:
        image, label = image.to(device), label.to(device)
        logits = model(image)
        acumulated_loss += loss_fn(logits, label).item()

        allpreds.append(logits.argmax(dim=1).cpu())
        alllabels.append(label.cpu())

    ypred = torch.cat(allpreds).numpy()
    ytrue = torch.cat(alllabels).numpy()

    metrics = {
        "loss": acumulated_loss / len(loader),
        **compute_metrics(ytrue, ypred, classes),
    }
    confusion = confusion_matrix(ytrue, ypred, labels=list(range(len(classes))))
    return metrics, confusion


def print_evaluation(evaluation):
    print(f"eval loss : {evaluation['loss']}")
    print(f"eval accuracy : {evaluation['accuracy']}")
    print(f"eval balanced acc : {evaluation['balanced_acc']}")
    print(f"eval f1 score : {evaluation['f1_macro']}")


def append_history(path, row):
    ## se escribe una fila por epoch y se cierra el fichero

    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


# constantes para el entrenamiento

MODEL_NAME = "resnet"
DATASET = "HAM10000"
EPOCHS = 30
LR = 1e-4
BATCH_SIZE = 64
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

## rutas a partir de este fichero, asi funciona se ejecute desde donde se ejecute
ROOT = Path(__file__).parents[1]
DATA_CFG = DATASETS[DATASET]
CSV_DIR = ROOT / DATA_CFG["csv_dir"]
IMG_DIR = ROOT / DATA_CFG["img_dir"]
get_transforms = DATA_CFG["transforms"]
## una carpeta por ejecucion: results/runs/<fecha>_<modelo>_<dataset>/
RUN_DIR = (
    ROOT / "results" / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}_{MODEL_NAME}_{DATASET}"
)
CHECKPOINT = RUN_DIR / f"best_{MODEL_NAME}_{DATASET}.pt"
HISTORY = RUN_DIR / "history.csv"


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    trainds = MedImageDataset(
        CSV_DIR / "train.csv",
        IMG_DIR,
        transform=get_transforms(train=True),
    )
    ## test y val usan las clases de train para que los indices coincidan

    testds = MedImageDataset(
        CSV_DIR / "test.csv",
        IMG_DIR,
        transform=get_transforms(train=False),
        classes=trainds.classes,
    )
    valds = MedImageDataset(
        CSV_DIR / "val.csv",
        IMG_DIR,
        transform=get_transforms(train=False),
        classes=trainds.classes,
    )

    classes = trainds.classes
    trainloader = DataLoader(
        trainds, num_workers=4, batch_size=BATCH_SIZE, shuffle=True
    )
    valloader = DataLoader(valds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)
    testloader = DataLoader(testds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)

    model = build_resnet18(len(classes), freeze_backbone=True)
    # model = build_efficientNet(len(classes), freeze_backbone=True)
    model = model.to(DEVICE)

    ## pesos por clase para compensar el desbalanceo
    loss_fn = torch.nn.CrossEntropyLoss(weight=trainds.class_weights().to(DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_f1 = -1.0
    best_epoch = -1
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    for i in range(EPOCHS):

        train_m = train_one_epoch(
            model, trainloader, loss_fn, optimizer, DEVICE, classes
        )
        evaluation, _ = evaluate(model, valloader, loss_fn, DEVICE, classes)

        print(f"----- epoch {i} -----")
        print(f"train loss : {train_m['loss']}")
        print_evaluation(evaluation)

        append_history(
            HISTORY,
            {
                "epoch": i,
                "lr": optimizer.param_groups[0]["lr"],
                **{f"train_{k}": v for k, v in train_m.items()},
                **{f"val_{k}": v for k, v in evaluation.items()},
            },
        )
        ## guardo el modelo si es el mejor hasta ahora en f1 de validacion
        if evaluation["f1_macro"] > best_f1:
            best_f1 = evaluation["f1_macro"]
            best_epoch = i
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes}, CHECKPOINT
            )
            print(f"mejor modelo guardado (f1 {best_f1})")

    ## evaluacion en test una sola vez, con el mejor modelo

    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE)["state_dict"])
    evaluation, confusion = evaluate(model, testloader, loss_fn, DEVICE, classes)
    print("----- test (mejor modelo) -----")
    print_evaluation(evaluation)

    # guardo los parametros con los que se entrena 

    test_out = {
        "config": {
            "model": MODEL_NAME,
            "dataset": DATASET,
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
        **evaluation,
        "confusion": confusion.tolist(),
    }
    (RUN_DIR / "test_metrics.json").write_text(json.dumps(test_out, indent=2))
    print(f"resultados guardados en {RUN_DIR}")


if __name__ == "__main__":
    main()
