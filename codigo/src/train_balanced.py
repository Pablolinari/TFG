"""
Igual que train.py pero con opciones para tratar el desbalanceo de clases.

Estrategias (IMBALANCE):
  none          cross entropy normal, sin compensar nada
  weights       cross entropy con pesos de frecuencia inversa (lo que hace train.py)
  sqrt_weights  cross entropy con pesos suavizados (raiz cuadrada)
  sampler       WeightedRandomSampler -> batches equilibrados, loss sin pesos
  focal         focal loss (gamma=2) con pesos suavizados

Ademas: scheduler coseno, ColorJitter en HAM10000 y opcion de descongelar
el backbone.

Se puede cambiar todo desde las constantes o desde la linea de comandos:
  uv run src/train_balanced.py --imbalance sampler --model efficientnet --dataset ODIR5K
"""

import argparse
import csv
from datetime import datetime
from functools import partial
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
from torch.utils.data import DataLoader, WeightedRandomSampler
import torch
from data import DATASETS, MedImageDataset
from losses import FocalLoss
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


## ---------------------------------------------------------------------------
## desbalanceo
## ---------------------------------------------------------------------------

IMBALANCE_OPTIONS = ["none", "weights", "sqrt_weights", "sampler", "focal"]


def build_sampler(trainds, power=1.0):
    """Sampler que saca cada clase con la misma probabilidad (power=1).

    Cada imagen tiene peso 1 / n_clase**power: con power=1 todas las clases
    suman lo mismo y los batches salen equilibrados; con power=0.5 se
    equilibra solo a medias. replacement=True porque las clases pequeñas
    tienen que salir repetidas (cada vez con un augmentation distinto).
    """
    labels = trainds.labels()
    counts = np.bincount(labels, minlength=len(trainds.classes))
    w_clase = 1.0 / counts.astype(np.float64) ** power
    w_muestra = torch.as_tensor(w_clase[labels], dtype=torch.double)
    return WeightedRandomSampler(w_muestra, num_samples=len(labels), replacement=True)


def build_loss(imbalance, trainds, device, focal_gamma=2.0):
    """Devuelve la loss de entrenamiento segun la estrategia elegida"""
    if imbalance in ("none", "sampler"):
        ## con sampler los batches ya vienen equilibrados: sin pesos para no
        ## compensar dos veces
        return torch.nn.CrossEntropyLoss()
    if imbalance == "weights":
        return torch.nn.CrossEntropyLoss(weight=trainds.class_weights(1.0).to(device))
    if imbalance == "sqrt_weights":
        return torch.nn.CrossEntropyLoss(weight=trainds.class_weights(0.5).to(device))
    if imbalance == "focal":
        return FocalLoss(gamma=focal_gamma, weight=trainds.class_weights(0.5).to(device))
    raise ValueError(f"IMBALANCE desconocido: {imbalance}")


# constantes para el entrenamiento (valores por defecto, se pueden cambiar
# desde la linea de comandos)

MODEL_NAME = "resnet"  # "resnet" | "efficientnet"
DATASET = "HAM10000"  # "HAM10000" | "ODIR5K"
IMBALANCE = "sqrt_weights"  # ver IMBALANCE_OPTIONS
FREEZE_BACKBONE = True  # True: solo se entrena la ultima capa
EPOCHS = 30
LR = 1e-4
BATCH_SIZE = 64
SEED = 42
FOCAL_GAMMA = 2.0
USE_SCHEDULER = True  # coseno de LR a 0 en EPOCHS epocas
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

## rutas a partir de este fichero, asi funciona se ejecute desde donde se ejecute
ROOT = Path(__file__).parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=MODEL_NAME, choices=["resnet", "efficientnet"])
    p.add_argument("--dataset", default=DATASET, choices=list(DATASETS))
    p.add_argument("--imbalance", default=IMBALANCE, choices=IMBALANCE_OPTIONS)
    p.add_argument(
        "--freeze-backbone",
        default=FREEZE_BACKBONE,
        action=argparse.BooleanOptionalAction,
        help="--no-freeze-backbone para entrenar la red entera",
    )
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--focal-gamma", type=float, default=FOCAL_GAMMA)
    p.add_argument(
        "--scheduler", default=USE_SCHEDULER, action=argparse.BooleanOptionalAction
    )
    return p.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_cfg = DATASETS[args.dataset]
    csv_dir = ROOT / data_cfg["csv_dir"]
    img_dir = ROOT / data_cfg["img_dir"]
    get_transforms = data_cfg["transforms"]
    ## ColorJitter solo en piel (las transformaciones de ODIR ya lo llevan)
    if args.dataset == "HAM10000":
        get_transforms = partial(get_transforms, color_jitter=True)

    ## una carpeta por ejecucion: results/runs/<fecha>_<modelo>_<dataset>_<estrategia>/
    run_name = f"{datetime.now():%Y%m%d-%H%M%S}_{args.model}_{args.dataset}_{args.imbalance}"
    if not args.freeze_backbone:
        run_name += "_ft"
    run_dir = ROOT / "results" / "runs" / run_name
    checkpoint = run_dir / f"best_{args.model}_{args.dataset}.pt"
    history = run_dir / "history.csv"

    trainds = MedImageDataset(
        csv_dir / "train.csv",
        img_dir,
        transform=get_transforms(train=True),
    )
    ## test y val usan las clases de train para que los indices coincidan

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
    print(trainds)

    classes = trainds.classes

    ## con sampler no se puede usar shuffle (el sampler ya decide el orden)
    if args.imbalance == "sampler":
        trainloader = DataLoader(
            trainds,
            num_workers=4,
            batch_size=args.batch_size,
            sampler=build_sampler(trainds),
        )
    else:
        trainloader = DataLoader(
            trainds, num_workers=4, batch_size=args.batch_size, shuffle=True
        )
    valloader = DataLoader(
        valds, num_workers=4, batch_size=args.batch_size, shuffle=False
    )
    testloader = DataLoader(
        testds, num_workers=4, batch_size=args.batch_size, shuffle=False
    )

    if args.model == "resnet":
        model = build_resnet18(len(classes), freeze_backbone=args.freeze_backbone)
    else:
        model = build_efficientNet(len(classes), freeze_backbone=args.freeze_backbone)
    model = model.to(DEVICE)

    ## loss de entrenamiento segun la estrategia de desbalanceo
    loss_fn = build_loss(args.imbalance, trainds, DEVICE, args.focal_gamma)
    ## en val/test siempre la misma loss (CE sin pesos) para poder comparar
    ## las estrategias entre si
    eval_loss_fn = torch.nn.CrossEntropyLoss()

    ## solo se optimizan los parametros que se entrenan
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.scheduler
        else None
    )

    best_f1 = -1.0
    best_epoch = -1
    run_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.epochs):

        train_m = train_one_epoch(
            model, trainloader, loss_fn, optimizer, DEVICE, classes
        )
        evaluation, _ = evaluate(model, valloader, eval_loss_fn, DEVICE, classes)

        print(f"----- epoch {i} -----")
        print(f"train loss : {train_m['loss']}")
        print_evaluation(evaluation)

        append_history(
            history,
            {
                "epoch": i,
                "lr": optimizer.param_groups[0]["lr"],
                **{f"train_{k}": v for k, v in train_m.items()},
                **{f"val_{k}": v for k, v in evaluation.items()},
            },
        )
        if scheduler is not None:
            scheduler.step()

        ## guardo el modelo si es el mejor hasta ahora en f1 de validacion
        if evaluation["f1_macro"] > best_f1:
            best_f1 = evaluation["f1_macro"]
            best_epoch = i
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes}, checkpoint
            )
            print(f"mejor modelo guardado (f1 {best_f1})")

    ## evaluacion en test una sola vez, con el mejor modelo

    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE)["state_dict"])
    evaluation, confusion = evaluate(model, testloader, eval_loss_fn, DEVICE, classes)
    print("----- test (mejor modelo) -----")
    print_evaluation(evaluation)

    # guardo los parametros con los que se entrena

    test_out = {
        "config": {
            "model": args.model,
            "dataset": args.dataset,
            "imbalance": args.imbalance,
            "freeze_backbone": args.freeze_backbone,
            "focal_gamma": args.focal_gamma if args.imbalance == "focal" else None,
            "scheduler": "cosine" if args.scheduler else None,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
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
    (run_dir / "test_metrics.json").write_text(json.dumps(test_out, indent=2))
    print(f"resultados guardados en {run_dir}")


if __name__ == "__main__":
    main()
