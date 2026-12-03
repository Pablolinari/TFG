"""
Gráficos de los resultados que genera train.py (y trainall.py).

Cada ejecución deja en results/runs/<run>/:
  - history.csv        -> una fila por época con train_* y val_*
  - test_metrics.json  -> métricas de test del mejor modelo + matriz de confusión

Cada función recibe el fichero que necesita y guarda el png en
<carpeta del fichero>/plots/. También devuelve la figura por si se usa
en un notebook.

Uso desde terminal (hace todos los gráficos de una ejecución):
    uv run src/plots.py results/runs/<run>
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e0e0e0",
        "lines.linewidth": 2,
        "figure.dpi": 120,
    }
)


def _save(fig, input_file, name):
    path = Path(input_file).parent / "plots" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print(f"guardado {path}")
    return fig


def _classes_from_history(df):
    ## las columnas por clase son val_recall_<clase>
    return [c.removeprefix("val_recall_") for c in df.columns if c.startswith("val_recall_")]


# ---------------------------------------------------------------- history.csv


def plot_train_val(history_csv, metric="loss"):
    """Train vs val de una métrica por época (loss, f1_macro, balanced_acc, accuracy...).
    Para la loss, si existe val_train_loss (train con pesos o focal) se añade la loss
    de val calculada con la misma función que train.
    La línea discontinua marca la época del mejor modelo (máximo val_f1_macro)."""
    df = pd.read_csv(history_csv)
    best = df.loc[df["val_f1_macro"].idxmax(), "epoch"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["epoch"], df[f"train_{metric}"], color=TRAIN_COLOR, label="train")
    ax.plot(df["epoch"], df[f"val_{metric}"], color=VAL_COLOR, label="val")
    ## si train usaba otra loss (pesos/focal), val evaluada tambien con esa loss
    if metric == "loss" and "val_train_loss" in df.columns:
        ax.plot(df["epoch"], df["val_train_loss"], color=VAL_COLOR, linestyle=":",
                label="val (loss de train)")
    ax.axvline(best, color="#888888", linestyle="--", linewidth=1,
               label=f"mejor época ({best})")
    ax.set_title(f"{metric}: train vs val")
    ax.set_xlabel("época")
    ax.set_ylabel(metric)
    ax.legend()
    return _save(fig, history_csv, f"train_val_{metric}.png")


def plot_val_per_class(history_csv, metric="recall"):
    """Recall (o f1) de validación de cada clase por época: qué clase no aprende."""
    df = pd.read_csv(history_csv)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, c in enumerate(_classes_from_history(df)):
        ax.plot(df["epoch"], df[f"val_{metric}_{c}"], color=COLORS[i % len(COLORS)], label=c)
    ax.set_title(f"val {metric} por clase")
    ax.set_xlabel("época")
    ax.set_ylim(0, 1.02)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    return _save(fig, history_csv, f"val_{metric}_per_class.png")


# ---------------------------------------------------------------- test_metrics.json


def plot_confusion(test_json, normalize=True):
    """Matriz de confusión de test. Normalizada por filas: la diagonal es el recall de cada clase."""
    data = json.loads(Path(test_json).read_text())
    classes = data["config"]["classes"]
    cm = np.array(data["confusion"], dtype=float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicho")
    ax.set_ylabel("real")
    ax.set_title("confusión test" + (" (normalizada)" if normalize else ""))
    for i in range(len(classes)):
        for j in range(len(classes)):
            txt = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax)
    name = "test_confusion.png" if normalize else "test_confusion_counts.png"
    return _save(fig, test_json, name)


def plot_test_per_class(test_json):
    """Recall y f1 de test de cada clase, con el número de imágenes de cada una."""
    data = json.loads(Path(test_json).read_text())
    classes = data["config"]["classes"]
    support = np.array(data["confusion"]).sum(axis=1)

    x = np.arange(len(classes))
    width = 0.4
    fig, ax = plt.subplots(figsize=(max(8, len(classes) * 1.2), 5))
    for k, m in enumerate(["recall", "f1"]):
        values = [data[f"{m}_{c}"] for c in classes]
        ax.bar(x + (k - 0.5) * width, values, width * 0.9, color=COLORS[k], label=m)
    ax.set_xticks(x, [f"{c}\n(n={n})" for c, n in zip(classes, support)])
    ax.set_ylim(0, 1.05)
    ax.set_title(f"test por clase  (f1 macro {data['f1_macro']:.3f})")
    ax.legend()
    return _save(fig, test_json, "test_per_class.png")


# ---------------------------------------------------------------- todo junto


def plot_run(run_dir):
    """Todos los gráficos de una carpeta de results/runs/."""
    run_dir = Path(run_dir)
    history, test = run_dir / "history.csv", run_dir / "test_metrics.json"
    for metric in ("loss", "f1_macro", "balanced_acc"):
        plot_train_val(history, metric)
    plot_val_per_class(history, "recall")
    if test.exists():  ## si el entrenamiento se cortó no hay test
        plot_confusion(test)
        plot_confusion(test, normalize=False)
        plot_test_per_class(test)
    plt.close("all")


if __name__ == "__main__":
    for run in sys.argv[1:]:
        plot_run(run)
