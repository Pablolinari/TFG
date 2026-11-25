"""
Gráficos de los resultados de train.py.


Los gráficos de una ejecución se guardan en <run>/plots/ y las
comparaciones en results/comparisons/.
"""

from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")  ## sin ventana, solo guarda ficheros (sirve en el servidor)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
RUNS_DIR = ROOT / "results" / "runs"
COMPARE_DIR = ROOT / "results" / "comparisons"

## colores fijos: la clase/ejecucion i siempre tiene el mismo color
COLORS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]
TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e0e0e0",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "figure.dpi": 120,
    }
)


# ---------------------------------------------------------------- carga


def get_run(run):
    """Acepta el nombre de la carpeta o la ruta completa."""
    run = Path(run)
    return run if run.exists() else RUNS_DIR / run


def last_run():
    runs = sorted(p for p in RUNS_DIR.iterdir() if (p / "metrics.csv").exists())
    return runs[-1]


def load_run(run):
    run = get_run(run)
    config = json.loads((run / "config.json").read_text())
    metrics = pd.read_csv(run / "metrics.csv")
    return config, metrics


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"guardado {path}")


# ---------------------------------------------------------------- una ejecución


def plot_curves(run, metrics_to_plot=("loss", "f1_macro", "balanced_acc")):
    """Train vs val por época. Sirve para ver sobreajuste o underfitting."""
    run = get_run(run)
    _, df = load_run(run)
    best = df.loc[df["is_best"], "epoch"].max()

    fig, axes = plt.subplots(
        1, len(metrics_to_plot), figsize=(5 * len(metrics_to_plot), 4)
    )
    for ax, m in zip(np.atleast_1d(axes), metrics_to_plot):
        ax.plot(df["epoch"], df[f"train_{m}"], color=TRAIN_COLOR, label="train")
        ax.plot(df["epoch"], df[f"val_{m}"], color=VAL_COLOR, label="val")
        ax.axvline(
            best,
            color="#888888",
            linestyle="--",
            linewidth=1,
            label=f"mejor época ({best})",
        )
        ax.set_title(m)
        ax.set_xlabel("época")
        ax.legend()
    save(fig, run / "plots" / "curves.png")


def plot_per_class(run, metric="recall", split="val"):
    """Métrica de cada clase por época. Muestra qué clase no aprende."""
    run = get_run(run)
    config, df = load_run(run)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, c in enumerate(config["classes"]):
        col = f"{split}_{metric}_{c}"
        if col in df:
            ax.plot(df["epoch"], df[col], color=COLORS[i % len(COLORS)], label=c)
    ax.set_title(f"{split} {metric} por clase")
    ax.set_xlabel("época")
    ax.set_ylim(0, 1.02)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    save(fig, run / "plots" / f"{split}_{metric}_per_class.png")


def plot_confusion(run, split="test", normalize=True):
    """Matriz de confusión. Normalizada por filas = recall de cada clase en la diagonal."""
    run = get_run(run)
    name = "test_confusion.csv" if split == "test" else "val_confusion_best.csv"
    cm = pd.read_csv(run / name, index_col=0)
    values = cm.to_numpy().astype(float)
    if normalize:
        values = values / values.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(values, cmap="Blues", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    ax.set_xlabel("predicho")
    ax.set_ylabel("real")
    ax.set_title(f"confusión {split}" + (" (normalizada)" if normalize else ""))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            txt = f"{values[i, j]:.2f}" if normalize else f"{int(values[i, j])}"
            color = "white" if values[i, j] > values.max() / 2 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax)
    save(fig, run / "plots" / f"{split}_confusion.png")


def plot_test_per_class(run):
    """Precision, recall y f1 de cada clase en test, junto al nº de imágenes."""
    run = get_run(run)
    rep = pd.read_csv(run / "test_classification_report.csv", index_col=0)
    rep = rep.drop(["accuracy", "macro avg", "weighted avg"], errors="ignore")

    x = np.arange(len(rep))
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(8, len(rep) * 1.2), 5))
    for k, m in enumerate(["precision", "recall", "f1-score"]):
        ax.bar(x + (k - 1) * width, rep[m], width * 0.9, color=COLORS[k], label=m)
    labels = [f"{c}\n(n={int(n)})" for c, n in zip(rep.index, rep["support"])]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("test por clase")
    ax.legend()
    save(fig, run / "plots" / "test_per_class.png")


def plot_run(run):
    """Todos los gráficos de una ejecución."""
    plot_curves(run)
    plot_per_class(run, "recall", "val")
    plot_per_class(run, "f1", "val")
    plot_confusion(run, "val")
    plot_confusion(run, "test")
    plot_test_per_class(run)


# ---------------------------------------------------------------- comparar ejecuciones


def compare_curves(runs, metric="val_f1_macro", name=None):
    """La misma métrica por época para varias ejecuciones."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, run in enumerate(runs):
        _, df = load_run(run)
        ax.plot(
            df["epoch"],
            df[metric],
            color=COLORS[i % len(COLORS)],
            label=get_run(run).name,
        )
    ax.set_title(metric)
    ax.set_xlabel("época")
    ax.legend(fontsize=8)
    save(fig, COMPARE_DIR / f"{name or metric}.png")


def compare_test(runs, metrics=("test_f1_macro", "test_balanced_acc", "test_accuracy")):
    """Métricas de test de varias ejecuciones en barras + tabla csv."""
    rows = []
    for run in runs:
        run = get_run(run)
        config = json.loads((run / "config.json").read_text())
        test = pd.read_csv(run / "test_metrics.csv").iloc[0]
        rows.append(
            {
                "run": run.name,
                "lr": config["lr"],
                "batch_size": config["batch_size"],
                "epochs": config["epochs"],
                **test.to_dict(),
            }
        )
    table = pd.DataFrame(rows)
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(COMPARE_DIR / "test_comparison.csv", index=False)
    print(f"guardado {COMPARE_DIR / 'test_comparison.csv'}")

    x = np.arange(len(metrics))
    width = 0.8 / len(table)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, row in table.iterrows():
        bars = ax.bar(
            x + i * width - 0.4 + width / 2,
            [row[m] for m in metrics],
            width * 0.9,
            color=COLORS[i % len(COLORS)],
            label=row["run"],
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, [m.replace("test_", "") for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_title("test")
    ax.legend(fontsize=8)
    save(fig, COMPARE_DIR / "test_comparison.png")


def compare_runs(runs):
    """Todas las comparaciones entre varias ejecuciones."""
    compare_curves(runs, "val_f1_macro")
    compare_curves(runs, "val_balanced_acc")
    compare_curves(runs, "val_loss")
    compare_curves(runs, "gap_f1_macro")
    compare_test(runs)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        compare_runs(sys.argv[1:])
    else:
        plot_run(last_run())
