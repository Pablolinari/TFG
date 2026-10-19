"""Crea un subconjunto ligero (2-3k imágenes) y desbalanceado de HAM10000.

- Una imagen por lesión (evita fuga de datos al particionar después).
- Cuotas por clase proporcionales a la distribución original, con un
  mínimo garantizado para que las clases minoritarias sean evaluables.
- No copia imágenes ni hace particiones: genera metadata{n_total}.csv con la
  misma estructura que HAM10000_metadata.csv, apuntando a las imágenes originales.

Uso:
    uv run scripts/split_hamm1000.py --n-total 3000
"""

import argparse
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

CLASES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
console = Console()


def asignar_cuotas(
    conteos: pd.Series, disponibles: pd.Series, n_total: int, minimo: int
) -> dict[str, int]:
    """Cuota por clase: proporcional al original, con un mínimo garantizado.

    El exceso (o defecto) que generan el redondeo y el mínimo se ajusta
    en la clase mayoritaria, de modo que la suma sea exactamente n_total.
    """
    props = conteos / conteos.sum()
    cuotas = {
        c: int(min(max(round(props[c] * n_total), minimo), disponibles[c]))
        for c in conteos.index
    }
    mayoritaria = conteos.idxmax()
    cuotas[mayoritaria] += n_total - sum(cuotas.values())
    if not 0 < cuotas[mayoritaria] <= disponibles[mayoritaria]:
        raise ValueError("n_total incompatible con las imágenes disponibles.")
    return cuotas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/HAM10000"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-total", type=int, default=3000)
    parser.add_argument("--min-por-clase", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = args.out or args.raw_dir / f"metadata{args.n_total}.csv"

    # 1. Metadatos, quedándonos solo con las imágenes que existen en disco
    meta = pd.read_csv(args.raw_dir / "HAM10000_metadata.csv")
    ids = {p.stem for p in args.raw_dir.rglob("*.jpg")}
    meta = meta[meta["image_id"].isin(ids)]
    console.log(f"{len(meta)} imágenes y {meta['lesion_id'].nunique()} lesiones encontradas")

    # 2. Una imagen por lesión (elegida al azar con semilla fija)
    lesiones = meta.sample(frac=1, random_state=args.seed).drop_duplicates("lesion_id")

    # 3. Cuotas por clase y muestreo
    conteos = meta["dx"].value_counts()
    disponibles = lesiones["dx"].value_counts()
    cuotas = asignar_cuotas(conteos, disponibles, args.n_total, args.min_por_clase)
    sub = pd.concat(
        lesiones[lesiones["dx"] == c].sample(n=k, random_state=args.seed)
        for c, k in cuotas.items()
    )

    # 4. Guardar con las mismas columnas que el original
    sub[meta.columns].to_csv(out, index=False)

    # 5. Resumen
    tabla = Table(title=f"Subconjunto HAM10000 ({len(sub)} imágenes)")
    for col in ["Clase", "Original", "% orig.", "Subconj.", "% subc."]:
        tabla.add_column(col, justify="right")
    for c in CLASES:
        tabla.add_row(
            c,
            str(conteos[c]),
            f"{100 * conteos[c] / conteos.sum():.1f}",
            str(cuotas[c]),
            f"{100 * cuotas[c] / len(sub):.1f}",
        )
    console.print(tabla)
    rho_orig = conteos.max() / conteos.min()
    rho_sub = max(cuotas.values()) / min(cuotas.values())
    console.print(f"Ratio de desbalanceo ρ: original {rho_orig:.1f} → subconjunto {rho_sub:.1f}")
    console.print(f"[green]Guardado en {out}[/green]")


if __name__ == "__main__":
    main()
