"""Punto de entrada de los experimentos.

Lee la configuración (dataset, modelo, hiperparámetros, semilla), crea los
DataLoaders por tarea con `data.py`, construye el modelo con `model.py` y
recorre las tareas llamando a las funciones de `engine.py`. Guarda los
checkpoints y los resultados. Se ejecuta con `uv run src/train.py`.
"""

import time

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import HammImageDataset, get_transforms
from model import build_resnet18

ROOT = Path(__file__).parents[1] / "data" / "HAM10000"
CSV = ROOT / "metadata3000.csv"
IMG_DIR = ROOT / "raw"
EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-4
SEED = 42
MODEL_NAME = "resnet18"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ytrue, ypred = [], []

    for x, y in loader:
        ypred.append(model(x.to(DEVICE)).argmax(1).cpu())
        ytrue.append(y)
    return torch.cat(ytrue).numpy(), torch.cat(ypred).numpy()


def main() -> dict:
    torch.manual_seed(SEED)
    train_full = HammImageDataset(CSV, IMG_DIR, transform=get_transforms(train=True))
    test_full = HammImageDataset(CSV, IMG_DIR, transform=get_transforms(train=False))
    print(train_full)

    labels = train_full.img_labels[train_full.LABEL_COL].to_numpy()
    idx_train, idx_test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=SEED
    )

    train_ds = Subset(train_full, idx_train.tolist())
    test_ds = Subset(test_full, idx_test.tolist())
    train_loader = DataLoader(
        train_ds, BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(test_ds, BATCH_SIZE, num_workers=4, pin_memory=True)

    model = build_resnet18(num_classes=len(train_full.classes)).to(DEVICE)
    # Pérdida ponderada por clase para compensar el desbalanceo
    criterion = nn.CrossEntropyLoss(weight=train_full.class_weights().to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    print(f"Entrenando en {DEVICE}: {len(train_ds)} train / {len(test_ds)} test")
    history = []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer)
        ytrue, ypred = evaluate(model, test_loader)
        acc = (ytrue == ypred).mean()
        bacc = balanced_accuracy_score(ytrue, ypred)
        print(
            f"Época {epoch}/{EPOCHS}  loss={loss:.4f}  acc={acc:.3f}  "
            f"bacc={bacc:.3f}  ({time.time() - t0:.0f}s)"
        )
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss),
                "acc": float(acc),
                "bacc": float(bacc),
                "time_s": time.time() - t0,
            }
        )

    report = classification_report(
        ytrue, ypred, target_names=train_full.classes, zero_division=0
    )
    print(report)

    CKPT_DIR = Path(__file__).parents[1] / "checkpoints"
    CKPT_DIR.mkdir(exist_ok=True)
    ckpt_path = CKPT_DIR / f"{MODEL_NAME}_seed{SEED}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": MODEL_NAME,
            "classes": list(train_full.classes),
            "idx_test": idx_test.tolist(),  # el split exacto, para no depender de recalcularlo
            "csv": str(CSV),
        },
        ckpt_path,
    )
    return {
        "device": DEVICE,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "classes": list(train_full.classes),
        "class_counts": {str(k): int(v) for k, v in train_full.class_counts().items()},
        "history": history,
        "final": history[-1] if history else None,
        "classification_report": classification_report(
            ytrue,
            ypred,
            target_names=train_full.classes,
            zero_division=0,
            output_dict=True,
        ),
        "classification_report_text": report,
        "checkpoint":str(ckpt_path),
    }


if __name__ == "__main__":
    main()
