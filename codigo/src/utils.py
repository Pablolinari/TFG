"""archivo con funciones auxiliares que no se muy bien donde poner"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import os
import torch
import csv

from torch.utils.data import WeightedRandomSampler

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)

LABEL_COL = 2
GROUP_COL = 0


## divide en train test y split pero manteniendo la distribucion de clases
def train_test_splitcsv(originalcsv, test_prop, val_prop, seed=42):
    root = Path(originalcsv).parent
    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    test_csv = root / "test.csv"

    df = pd.read_csv(originalcsv)
    nsplits = round(1 / test_prop)
    sgfk = StratifiedGroupKFold(n_splits=nsplits, shuffle=True, random_state=seed)
    idxtrain, idxtest = next(
        sgfk.split(df, df[df.columns[LABEL_COL]], groups=df[df.columns[GROUP_COL]])
    )

    dftrain = df.iloc[idxtrain].reset_index(drop=True)
    dftest = df.iloc[idxtest].reset_index(drop=True)

    # val_prop es sobre el total, asi que sobre lo que queda tras quitar test es mayor
    nsplits = round((1 - test_prop) / val_prop)
    sgfk = StratifiedGroupKFold(n_splits=nsplits, shuffle=True, random_state=seed)
    idxtrain, idxval = next(
        sgfk.split(
            dftrain,
            dftrain[dftrain.columns[LABEL_COL]],
            groups=dftrain[dftrain.columns[GROUP_COL]],
        )
    )

    dfval = dftrain.iloc[idxval].reset_index(drop=True)
    dftrain = dftrain.iloc[idxtrain].reset_index(drop=True)

    dftrain.to_csv(train_csv, index=False)
    dfval.to_csv(val_csv, index=False)
    dftest.to_csv(test_csv, index=False)


# aplica train test split a ham10000
def split_hamm(testprop, valprop, seed=42):
    root = Path(__file__).parents[1] / "data" / "HAM10000"
    csv = root / "HAM10000_metadata.csv"
    img_dir = root / "raw"
    train_csv = os.path.join(root, "train.csv")
    val_csv = os.path.join(root, "val.csv")
    test_csv = os.path.join(root, "test.csv")
    train_test_splitcsv(
        originalcsv=csv, test_prop=testprop, val_prop=valprop, seed=seed
    )
    print("split HAMM1000 creado")


# aplica train test split a odir
def split_odir(testprop, valprop, seed=42):
    root = Path(__file__).parents[1] / "data" / "ODIR5K" / "raw"
    csv = root / "prepared.csv"
    img_dir = root / "preprocessed_images"
    train_csv = os.path.join(root, "train.csv")
    val_csv = os.path.join(root, "val.csv")
    test_csv = os.path.join(root, "test.csv")
    train_test_splitcsv(
        originalcsv=csv, test_prop=testprop, val_prop=valprop, seed=seed
    )
    print("split ODIR5k creado")


## funcion auxiliar para ver los datos
def print_evaluation(evaluation):
    print(f"eval loss : {evaluation['loss']}")
    if "train_loss" in evaluation:
        print(f"eval loss (loss de train) : {evaluation['train_loss']}")
    print(f"eval accuracy : {evaluation['accuracy']}")
    print(f"eval balanced acc : {evaluation['balanced_acc']}")
    print(f"eval f1 score : {evaluation['f1_macro']}")


# funcion auxiliar para aniadir a csv
def append_history(path, row):
    ## se escribe una fila por epoch y se cierra el fichero

    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


##Sampler que saca cada clase con la misma probabilidad (power=1)
##Cada imagen tiene peso 1 / n_clase**power,con mayor power , mas peso ganana
##las clases desbalanceadas
def build_sampler(trainds, power=1.0):

    labels = trainds.labels()
    counts = np.bincount(labels, minlength=len(trainds.classes))
    w_clase = 1.0 / counts.astype(np.float64) ** power
    w_muestra = torch.as_tensor(w_clase[labels], dtype=torch.double)
    return WeightedRandomSampler(w_muestra, num_samples=len(labels), replacement=True)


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
