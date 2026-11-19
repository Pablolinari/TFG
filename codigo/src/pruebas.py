"""Comprobaciones de los splits train/test.

Para cada dataset:
  - Histograma con la distribución de clases del CSV original, train y test.
  - Ids repetidos: dentro de cada CSV y compartidos entre train y test
    (fuga de pacientes/lesiones entre splits).
  - Ids sueltos: los del original que no han caído en ningún split, y los de
    los splits que no aparecen en el original.

Uso (desde codigo/):  uv run src/pruebas.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Mismas posiciones de columna que en utils.py (no se importa utils porque
# al importarlo regenera los splits).
GROUP_COL = 0  # id de paciente/lesión (lesion_id, ID)
IMAGE_COL = 1  # id de imagen (image_id, filename)
LABEL_COL = 2  # clase (dx, labels)

DATA = Path(__file__).parents[1] / "data"
DATASETS = {
    "HAM10000": DATA / "HAM10000" / "HAM10000_metadata.csv",
    "ODIR5K": DATA / "ODIR5K" / "raw" / "prepared.csv",
}
OUT_DIR = Path(__file__).parents[1] / "results" / "splits"

# Máximo de filas por id de grupo (None = sin límite). En ODIR cada paciente
# tiene como mucho 2 imágenes: un ojo izquierdo y uno derecho.
MAX_REP = {"ODIR5K": 2}


def comprobar_ojos(df, split):
    """ODIR: cada ID como mucho 2 veces, y si son 2, un _left y un _right."""
    ok = True
    cuentas = col(df, GROUP_COL).value_counts()
    print(f"[info] {split}: {cuentas.value_counts().sort_index().to_dict()} "
          "(nº de veces que aparece un ID: nº de IDs)")

    demasiados = cuentas[cuentas > MAX_REP["ODIR5K"]]
    if len(demasiados):
        print(f"[ERROR] {split}: {len(demasiados)} IDs aparecen más de 2 veces, "
              f"p.ej. {demasiados.head().to_dict()}")
        ok = False

    ojo = col(df, IMAGE_COL).str.extract(r"_(left|right)$")[0]
    pares = df[col(df, GROUP_COL).map(cuentas) == 2]
    mal = (ojo[pares.index].groupby(col(pares, GROUP_COL)).nunique() != 2)
    if mal.any():
        print(f"[ERROR] {split}: {mal.sum()} IDs repetidos que no son un ojo izq. + uno dcho., "
              f"p.ej. {mal[mal].index[:5].tolist()}")
        ok = False
    if ok:
        print(f"[OK] {split}: ningún ID aparece más de 2 veces y los pares son izq. + dcho.")
    return ok


def col(df, i):
    return df[df.columns[i]]


def comprobar_ids(nombre, original, train, test):
    print(f"\n===== {nombre} =====")
    print(f"filas: original={len(original)}  train={len(train)}  test={len(test)}  "
          f"(train+test={len(train) + len(test)})")
    ok = True

    for i, tipo in ((IMAGE_COL, "imagen"), (GROUP_COL, "grupo")):
        ids_orig = set(col(original, i))
        ids_train = set(col(train, i))
        ids_test = set(col(test, i))
        print(f"\n-- ids de {tipo} ({original.columns[i]}) --")

        # Repetidos dentro de cada CSV. Para el id de grupo es normal
        # (un paciente/lesión con varias imágenes), así que solo se informa.
        for split, df in (("original", original), ("train", train), ("test", test)):
            rep = col(df, i)[col(df, i).duplicated()].unique()
            if len(rep):
                aviso = "ERROR" if tipo == "imagen" else "info"
                print(f"[{aviso}] {split}: {len(rep)} ids repetidos, p.ej. {rep[:5].tolist()}")
                ok &= tipo != "imagen"

        if tipo == "grupo" and MAX_REP.get(nombre):
            for split, df in (("original", original), ("train", train), ("test", test)):
                ok &= comprobar_ojos(df, split)

        # Compartidos entre train y test: fuga en ambos casos.
        comunes = ids_train & ids_test
        if comunes:
            print(f"[ERROR] {len(comunes)} ids en train y test a la vez, p.ej. {sorted(comunes)[:5]}")
            ok = False
        else:
            print("[OK] ningún id compartido entre train y test")

        # Sueltos.
        sin_split = ids_orig - ids_train - ids_test
        fuera_orig = (ids_train | ids_test) - ids_orig
        if sin_split:
            print(f"[ERROR] {len(sin_split)} ids del original sin split, p.ej. {sorted(sin_split)[:5]}")
            ok = False
        if fuera_orig:
            print(f"[ERROR] {len(fuera_orig)} ids en los splits que no están en el original, "
                  f"p.ej. {sorted(fuera_orig)[:5]}")
            ok = False
        if not sin_split and not fuera_orig:
            print("[OK] ningún id suelto")

    print(f"\n{nombre}: {'TODO CORRECTO' if ok else 'HAY PROBLEMAS'}")


def histograma(nombre, original, train, test):
    dist = pd.DataFrame({
        split: col(df, LABEL_COL).value_counts(normalize=True)
        for split, df in (("original", original), ("train", train), ("test", test))
    }).fillna(0).sort_values("original", ascending=False)

    print(f"\nDistribución de clases {nombre} (%):")
    print((dist * 100).round(2).to_string())

    ax = dist.plot.bar(figsize=(10, 5), width=0.8)
    ax.set_title(f"{nombre}: distribución de clases por split")
    ax.set_xlabel(original.columns[LABEL_COL])
    ax.set_ylabel("proporción")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{nombre}_distribucion.png"
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"histograma guardado en {out}")


def main():
    for nombre, csv in DATASETS.items():
        root = csv.parent
        original = pd.read_csv(csv)
        train = pd.read_csv(root / "train.csv")
        test = pd.read_csv(root / "test.csv")
        comprobar_ids(nombre, original, train, test)
        histograma(nombre, original, train, test)


if __name__ == "__main__":
    main()
