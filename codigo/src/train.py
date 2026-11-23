from pathlib import Path
import random

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
import torch
from data import MedImageDataset, get_transforms_odir
from model import build_resnet18


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    acumulated_loss = 0.0
    model.train(True)
    for image, label in loader:
        image, label = image.to(device), label.to(device)

        optimizer.zero_grad()

        pred = model(image)

        loss = loss_fn(pred, label)
        loss.backward()

        optimizer.step()

        acumulated_loss += loss.item()

    return acumulated_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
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
        "accuracy": accuracy_score(ytrue, ypred),
        "balanced_acc": balanced_accuracy_score(ytrue, ypred),
        "f1_macro": f1_score(ytrue, ypred, average="macro", zero_division=0),
        "confusion": confusion_matrix(ytrue, ypred),
    }


EPOCHS = 10
LR = 1e-4
BATCH_SIZE = 64
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

## rutas a partir de este fichero, asi funciona se ejecute desde donde se ejecute
ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "data" / "ODIR5K" / "raw"
IMG_DIR = DATA_DIR / "preprocessed_images"
CHECKPOINT = ROOT / "results" /"models"/ "best_resnet18_odir.pt"


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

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
    trainloader = DataLoader(trainds, num_workers=4, batch_size=BATCH_SIZE, shuffle=True)
    valloader = DataLoader(valds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)
    testloader = DataLoader(testds, num_workers=4, batch_size=BATCH_SIZE, shuffle=False)

    model = build_resnet18(len(trainds.classes))
    model = model.to(DEVICE)

    ## pesos por clase para compensar el desbalanceo
    loss_fn = torch.nn.CrossEntropyLoss(weight=trainds.class_weights().to(DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    accloss = 0.0
    best_f1 = -1.0
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, EPOCHS):
        epochloss = train_one_epoch(model, trainloader, loss_fn, optimizer, DEVICE)
        evaluation = evaluate(model,valloader,loss_fn,DEVICE)
        print(f"----- epoch {i} -----")
        print(f"train loss : {epochloss}")
        print(f"eval loss in : {evaluation["loss"]}")
        print(f"eval accuracy : {evaluation["accuracy"]}")
        print(f"eval balanced acc : {evaluation["balanced_acc"]}")
        print(f"eval f1 score : {evaluation["f1_macro"]}")
        print(f"eval confusion mat : {evaluation["confusion"]}")
        accloss +=epochloss

        ## guardo el modelo si es el mejor hasta ahora en f1 de validacion
        if evaluation["f1_macro"] > best_f1:
            best_f1 = evaluation["f1_macro"]
            torch.save({"state_dict": model.state_dict(), "classes": trainds.classes}, CHECKPOINT)
            print(f"mejor modelo guardado (f1 {best_f1})")
    print(f"Total train loss : {accloss/EPOCHS}")

    ## evaluacion en test una sola vez, con el mejor modelo
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE)["state_dict"])
    evaluation = evaluate(model,testloader,loss_fn,DEVICE)
    print("----- test (mejor modelo) -----")
    print(f"test loss : {evaluation["loss"]}")
    print(f"test accuracy : {evaluation["accuracy"]}")
    print(f"test balanced acc : {evaluation["balanced_acc"]}")
    print(f"test f1 score : {evaluation["f1_macro"]}")
    print(f"test confusion mat : {evaluation["confusion"]}")


if __name__ == "__main__":
    main()
