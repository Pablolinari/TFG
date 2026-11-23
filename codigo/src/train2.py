from datetime import datetime
from pathlib import Path
import json
import random
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch
from data import IMAGENET_MEAN, IMAGENET_STD, MedImageDataset, get_transforms_odir
from model import build_resnet18


def compute_metrics(ytrue, ypred, classes):
    labels = list(range(len(classes)))
    metrics = {
        "accuracy": accuracy_score(ytrue, ypred),
        "balanced_acc": balanced_accuracy_score(ytrue, ypred),
        "f1_macro": f1_score(ytrue, ypred, average="macro", zero_division=0),
        "f1_weighted": f1_score(ytrue, ypred, average="weighted", zero_division=0),
    }
    ## metricas por clase: con datos desbalanceados es lo que dice que clase falla
    recalls = recall_score(ytrue, ypred, labels=labels, average=None, zero_division=0)
    f1s = f1_score(ytrue, ypred, labels=labels, average=None, zero_division=0)
    for c, r, f in zip(classes, recalls, f1s):
        metrics[f"recall_{c}"] = r
        metrics[f"f1_{c}"] = f
    return metrics


def train_one_epoch(model, loader, loss_fn, optimizer, device, classes, writer=None, epoch=0):
    acumulated_loss = 0.0
    allpreds, alllabels = [], []
    model.train(True)
    for step, (image, label) in enumerate(loader):
        image, label = image.to(device), label.to(device)

        optimizer.zero_grad()

        pred = model(image)

        loss = loss_fn(pred, label)
        loss.backward()

        ## norma total del gradiente (max_norm=inf -> no recorta nada, solo la calcula)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))

        optimizer.step()

        acumulated_loss += loss.item()

        ## tensorboard: curvas por batch para ver el entrenamiento en directo
        if writer is not None:
            global_step = epoch * len(loader) + step
            writer.add_scalar("batch/loss", loss.item(), global_step)
            writer.add_scalar("batch/grad_norm", grad_norm.item(), global_step)
            writer.add_scalar("batch/lr", optimizer.param_groups[0]["lr"], global_step)
        allpreds.append(pred.argmax(dim=1).detach().cpu())
        alllabels.append(label.cpu())

    ypred = torch.cat(allpreds).numpy()
    ytrue = torch.cat(alllabels).numpy()
    return {"loss": acumulated_loss / len(loader), **compute_metrics(ytrue, ypred, classes)}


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

    return {
        "loss": acumulated_loss / len(loader),
        **compute_metrics(ytrue, ypred, classes),
        "confusion": confusion_matrix(ytrue, ypred, labels=list(range(len(classes)))),
        "ytrue": ytrue,
        "ypred": ypred,
    }


MODEL_NAME = "resnet18"
DATASET = "ODIR5K"
EPOCHS = 10
LR = 1e-4
BATCH_SIZE = 64
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

## rutas a partir de este fichero, asi funciona se ejecute desde donde se ejecute
ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "data" / DATASET / "raw"
IMG_DIR = DATA_DIR / "preprocessed_images"
RUNS_DIR = ROOT / "results" / "runs"


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "desconocido"


def save_confusion(cm, classes, path):
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(path)


def log_metrics(writer, metrics, epoch, classes):
    """Escribe en tensorboard las metricas globales y las de cada clase."""
    for k in ("loss", "accuracy", "balanced_acc", "f1_macro", "f1_weighted"):
        writer.add_scalar(f"metrics/{k}", metrics[k], epoch)
    for c in classes:
        writer.add_scalar(f"recall_per_class/{c}", metrics[f"recall_{c}"], epoch)
        writer.add_scalar(f"f1_per_class/{c}", metrics[f"f1_{c}"], epoch)


def confusion_figure(cm, classes, title):
    """Matriz de confusion normalizada por filas (diagonal = recall de cada clase)."""
    values = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicho")
    ax.set_ylabel("real")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if values[i, j] > 0.5 else "black"
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def denormalize(images):
    """Deshace la normalizacion de imagenet para ver las imagenes como son."""
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ## una carpeta por ejecucion: results/runs/<fecha>_<modelo>_<dataset>/
    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{MODEL_NAME}_{DATASET}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"guardando resultados en {run_dir}")

    trainds = MedImageDataset(
        DATA_DIR / "train.csv",
        IMG_DIR,
        transform=get_transforms_odir(train=True),
    )
    ## test y val usan las clases de train para que los indices coincidan
    testds = MedImageDataset(
        DATA_DIR / "test.csv",
        IMG_DIR,
        transform=get_transforms_odir(train=False),
        classes=trainds.classes,
    )
    valds = MedImageDataset(
        DATA_DIR / "val.csv",
        IMG_DIR,
        transform=get_transforms_odir(train=False),
        classes=trainds.classes,
    )
    classes = trainds.classes
    trainloader = DataLoader(trainds, num_workers=4, batch_size=BATCH_SIZE, shuffle=True)
    valloader = DataLoader(valds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)
    testloader = DataLoader(testds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)

    model = build_resnet18(len(classes),freeze_backbone=True)
    model = model.to(DEVICE)

    ## pesos por clase para compensar el desbalanceo
    class_weights = trainds.class_weights()
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    ## config.json: todo lo necesario para reproducir y reconstruir el modelo
    config = {
        "model": MODEL_NAME,
        "dataset": DATASET,
        "epochs": EPOCHS,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "device": DEVICE,
        "optimizer": type(optimizer).__name__,
        "loss": "CrossEntropyLoss(class_weights)",
        "num_classes": len(classes),
        "classes": classes,
        "class_weights": class_weights.tolist(),
        "train_counts": trainds.class_counts().reindex(classes, fill_value=0).tolist(),
        "val_counts": valds.class_counts().reindex(classes, fill_value=0).tolist(),
        "test_counts": testds.class_counts().reindex(classes, fill_value=0).tolist(),
        "git_commit": git_commit(),
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    ## tensorboard: un writer para train y otro para val, asi salen superpuestas
    ## en la misma grafica. Ver con: uv run tensorboard --logdir results/runs
    tb_dir = run_dir / "tensorboard"
    train_writer = SummaryWriter(tb_dir / "train")
    val_writer = SummaryWriter(tb_dir / "val")
    train_writer.add_text("config", f"```\n{json.dumps(config, indent=2, ensure_ascii=False)}\n```")
    ## un batch de train tal cual entra al modelo, para comprobar las transformaciones
    sample_images, _ = next(iter(trainloader))
    train_writer.add_images("train_batch", denormalize(sample_images[:16]), 0)

    best_ckpt = run_dir / "best_model.pt"
    last_ckpt = run_dir / "last_model.pt"
    metrics_csv = run_dir / "metrics.csv"
    best_f1 = -1.0
    best_epoch = -1

    for epoch in range(EPOCHS):
        t0 = time.time()
        train_m = train_one_epoch(model, trainloader, loss_fn, optimizer, DEVICE, classes,
                                  writer=train_writer, epoch=epoch)
        val_m = evaluate(model, valloader, loss_fn, DEVICE, classes)

        log_metrics(train_writer, train_m, epoch, classes)
        log_metrics(val_writer, val_m, epoch, classes)
        val_writer.add_scalar("gap/f1_macro", train_m["f1_macro"] - val_m["f1_macro"], epoch)
        val_writer.add_scalar("gap/loss", val_m["loss"] - train_m["loss"], epoch)
        val_writer.add_figure(
            "confusion/val", confusion_figure(val_m["confusion"], classes, f"val epoch {epoch}"), epoch
        )
        for name, p in model.named_parameters():
            train_writer.add_histogram(f"weights/{name}", p.detach().cpu(), epoch)
        train_writer.flush()
        val_writer.flush()

        is_best = val_m["f1_macro"] > best_f1
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "time_s": round(time.time() - t0, 1),
            **{f"train_{k}": v for k, v in train_m.items()},
            **{f"val_{k}": v for k, v in val_m.items() if k not in ("confusion", "ytrue", "ypred")},
            ## diferencias train-val: si crecen, hay sobreajuste
            "gap_loss": val_m["loss"] - train_m["loss"],
            "gap_f1_macro": train_m["f1_macro"] - val_m["f1_macro"],
            "is_best": is_best,
        }
        ## se escribe cada epoca, asi si se corta el entrenamiento no se pierde nada
        pd.DataFrame([row]).to_csv(
            metrics_csv, mode="a", header=not metrics_csv.exists(), index=False
        )

        print(f"----- epoch {epoch} ({row['time_s']}s) -----")
        print(f"train loss {train_m['loss']:.4f} | f1 {train_m['f1_macro']:.4f} | bal acc {train_m['balanced_acc']:.4f}")
        print(f"val   loss {val_m['loss']:.4f} | f1 {val_m['f1_macro']:.4f} | bal acc {val_m['balanced_acc']:.4f}")

        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "classes": classes,
            "config": config,
            "val_metrics": {k: row[f"val_{k}"] for k in ("loss", "f1_macro", "balanced_acc")},
        }
        torch.save(checkpoint, last_ckpt)

        ## guardo el modelo si es el mejor hasta ahora en f1 de validacion
        if is_best:
            best_f1 = val_m["f1_macro"]
            best_epoch = epoch
            torch.save(checkpoint, best_ckpt)
            save_confusion(val_m["confusion"], classes, run_dir / "val_confusion_best.csv")
            print(f"mejor modelo guardado (f1 {best_f1:.4f})")

    ## evaluacion en test una sola vez, con el mejor modelo
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE)["state_dict"])
    test_m = evaluate(model, testloader, loss_fn, DEVICE, classes)

    test_row = {
        "best_epoch": best_epoch,
        **{f"test_{k}": v for k, v in test_m.items() if k not in ("confusion", "ytrue", "ypred")},
    }
    pd.DataFrame([test_row]).to_csv(run_dir / "test_metrics.csv", index=False)
    save_confusion(test_m["confusion"], classes, run_dir / "test_confusion.csv")
    ## precision / recall / f1 / soporte por clase en test
    report = classification_report(
        test_m["ytrue"], test_m["ypred"],
        labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(run_dir / "test_classification_report.csv")

    ## tensorboard: resultado de test y pestaña HPARAMS para comparar ejecuciones
    val_writer.add_figure(
        "confusion/test", confusion_figure(test_m["confusion"], classes, "test (mejor modelo)"), best_epoch
    )
    val_writer.add_hparams(
        {"model": MODEL_NAME, "dataset": DATASET, "lr": LR, "batch_size": BATCH_SIZE,
         "epochs": EPOCHS, "seed": SEED},
        {"hparam/test_f1_macro": test_m["f1_macro"],
         "hparam/test_balanced_acc": test_m["balanced_acc"],
         "hparam/test_accuracy": test_m["accuracy"],
         "hparam/best_val_f1_macro": best_f1,
         "hparam/best_epoch": best_epoch},
        run_name=".",
    )
    train_writer.close()
    val_writer.close()

    print("----- test (mejor modelo) -----")
    print(f"test loss {test_m['loss']:.4f} | f1 {test_m['f1_macro']:.4f} | bal acc {test_m['balanced_acc']:.4f}")
    print(f"test confusion mat :\n{test_m['confusion']}")
    print(f"resultados en {run_dir}")


if __name__ == "__main__":
    main()
