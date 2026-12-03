"""
Entrenamiento base (sin aprendizaje continuo) sobre un dataset medico.

Estrategia de balanceo (--balance), solo se aplica una a la vez:
  none     cross entropy normal
  loss     cross entropy con pesos (N / (K * n_c)) ** power
  sampler  WeightedRandomSampler con pesos 1 / n_c ** power, loss sin pesos
  focal    focal loss (gamma = --gamma) con pesos de clase (N / (K * n_c)) ** power
           (--power 0 para focal loss sin pesos)
--power 1.0 = frecuencia inversa, 0.5 = raiz cuadrada (mas suave)
"""

from datetime import datetime
import json
from pathlib import Path
import random
import argparse

import numpy as np
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
import torch
from data import DATASETS, MedImageDataset
from model import build_resnet18, build_efficientNet
from utils import build_sampler, print_evaluation, append_history, compute_metrics
from losses import FocalLoss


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
def evaluate(model, loader, loss_fn,device, classes,trainloss_fn=None):
    model.eval()
    acumulated_loss = 0
    acumulated_trainloss=0
    allpreds, alllabels = [], []

    for image, label in loader:
        image, label = image.to(device), label.to(device)
        logits = model(image)
        acumulated_loss += loss_fn(logits, label).item()
        if trainloss_fn is not None:
            acumulated_trainloss += trainloss_fn(logits, label).item()

        allpreds.append(logits.argmax(dim=1).cpu())
        alllabels.append(label.cpu())

    ypred = torch.cat(allpreds).numpy()
    ytrue = torch.cat(alllabels).numpy()


    metrics = {"loss": acumulated_loss / len(loader)}
    ## loss de val con la misma funcion que train (pesos o focal), si es distinta
    if trainloss_fn is not None:
        metrics["train_loss"] = acumulated_trainloss / len(loader)
    metrics.update(compute_metrics(ytrue, ypred, classes))
    confusion = confusion_matrix(ytrue, ypred, labels=list(range(len(classes))))
    return metrics, confusion


# constantes para el entrenamiento

MODEL_NAME = "resnet"
DATASET = "HAM10000"
EPOCHS = 30
LR = 1e-4
BATCH_SIZE = 64
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FREEZE_BACKBONE = True
USE_SCHEDULER = True
BALANCE = "loss"
POWER = 1.0
GAMMA = 2.0
## rutas a partir de este fichero, asi funciona se ejecute desde donde se ejecute
ROOT = Path(__file__).parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=MODEL_NAME, choices=["resnet", "efficientnet"])
    p.add_argument("--dataset", default=DATASET, choices=list(DATASETS))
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
    p.add_argument(
        "--scheduler", default=USE_SCHEDULER, action=argparse.BooleanOptionalAction
    )

    p.add_argument(
        "--balance",
        default=BALANCE,
        choices=["none", "loss", "sampler", "focal"],
        help="como se compensa el desbalanceo solo una tecnica a la vez",
    )
    p.add_argument(
        "--power",
        type=float,
        default=POWER,
        help="fuerza del balanceo: 1.0 frecuencia inversa, 0.5 raiz cuadrada",
    )
    p.add_argument(
        "--gamma",
        type=float,
        default=GAMMA,
        help="gamma de la focal loss (solo con --balance focal); 0 = cross entropy",
    )
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset = DATASETS[args.dataset]
    CSV_DIR = ROOT / dataset["csv_dir"]
    IMG_DIR = ROOT / dataset["img_dir"]
    get_transforms = dataset["transforms"]

    ## una carpeta por ejecucion: results/runs/<fecha>_<modelo>_<dataset>_<balance>_p<power>[_ft]/
    run_name = f"{datetime.now():%Y%m%d-%H%M%S}_{args.model}_{args.dataset}"
    if args.balance != "none":
        run_name += f"_{args.balance}_p{args.power:g}"
        if args.balance == "focal":
            run_name += f"_g{args.gamma:g}"
    else:
        run_name += "_none"
    if not args.freeze_backbone:
        run_name += "_ft"
    run_dir = ROOT / "results" / "runs" / run_name
    checkpoint = run_dir / f"best_{args.model}_{args.dataset}.pt"
    history = run_dir / "history.csv"
    run_dir.mkdir(parents=True, exist_ok=True)

    trainds = MedImageDataset(
        CSV_DIR / "train.csv",
        IMG_DIR,
        transform=get_transforms(train=True),
    )

    ## test y val usan las clases de train para que los indices coincidan
    ## por si no hay suficientes muestras y una clase no sale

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
    ## balanceo: o sampler o pesos en la loss, nunca las dos cosas a la vez
    ## (si no, la compensacion se multiplica y las minoritarias pasan a dominar)
    if args.balance == "sampler":
        trainloader = DataLoader(
            trainds,
            num_workers=4,
            batch_size=args.batch_size,
            sampler=build_sampler(trainds, power=args.power),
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

    classes = trainds.classes
    if args.model == "resnet":
        model = build_resnet18(len(classes), freeze_backbone=args.freeze_backbone)
    else:
        model = build_efficientNet(len(classes), freeze_backbone=args.freeze_backbone)
    model = model.to(DEVICE)

    if args.balance == "loss":
        weights = trainds.class_weights(power=args.power).to(DEVICE)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    elif args.balance == "focal":
        weights = trainds.class_weights(power=args.power).to(DEVICE)
        loss_fn = FocalLoss(gamma=args.gamma, weight=weights)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    ## val y test siempre sin pesos, para que la loss sea comparable entre runs
    eval_loss_fn = torch.nn.CrossEntropyLoss()
    ## si se entrena con otra loss (pesos o focal), val/test tambien se evaluan con
    ## ella para poder compararla con la loss de train en la misma escala
    train_loss_eval = loss_fn if args.balance in ("loss", "focal") else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = None
    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
    best_f1 = -1.0
    best_epoch = -1

    for i in range(args.epochs):

        train_m = train_one_epoch(
            model, trainloader, loss_fn, optimizer, DEVICE, classes
        )
        evaluation, _ = evaluate(
            model, valloader, eval_loss_fn, DEVICE, classes, trainloss_fn=train_loss_eval
        )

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
    evaluation, confusionmat = evaluate(
        model, testloader, eval_loss_fn, DEVICE, classes, trainloss_fn=train_loss_eval
    )
    print("----- test (mejor modelo) -----")
    print_evaluation(evaluation)

    # guardo los parametros con los que se entrena

    test_out = {
        "config": {
            ## todos los argumentos con los que se lanzo (model, dataset, lr,
            ## freeze_backbone, scheduler, balance, power...)
            **vars(args),
            "device": DEVICE,
            "classes": list(classes),
            "n_train": len(trainds),
            "n_val": len(valds),
            "n_test": len(testds),
        },
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_f1),
        **evaluation,
        "confusion": confusionmat.tolist(),
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(test_out, indent=2))
    print(f"resultados guardados en {run_dir}")


if __name__ == "__main__":
    main()
