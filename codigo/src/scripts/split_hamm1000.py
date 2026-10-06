"""Crea un subconjunto ligero (2-3k imágenes) y desbalanceado de HAM10000.

- Una imagen por lesión (evita fuga de datos entre train/val/test).
- Cuotas por clase proporcionales a la distribución original, con un
  mínimo garantizado para que las clases minoritarias sean evaluables.
- Partición estratificada train/val/test (70/15/15).
- Imágenes redimensionadas con recorte central a size x size.

Uso:
    uv run scripts/make_ham_subset.py --n-total 2500 --size 224
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from rich.console import Console
from rich.progress import track
from rich.table import Table
from sklearn.model_selection import train_test_split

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
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ham10000"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-total", type=int, default=2500)
    parser.add_argument("--min-por-clase", type=int, default=40)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"data/processed/ham_subset_{args.n_total}")

    # 1. Metadatos y localización de las imágenes (están repartidas en dos carpetas)
    meta = pd.read_csv(args.raw_dir / "HAM10000_metadata.csv")
    rutas = {p.stem: p for p in args.raw_dir.rglob("*.jpg")}
    meta = meta[meta["image_id"].isin(rutas)]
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

    # 4. Partición estratificada 70/15/15
    train, resto = train_test_split(
        sub, test_size=0.30, stratify=sub["dx"], random_state=args.seed
    )
    val, test = train_test_split(
        resto, test_size=0.50, stratify=resto["dx"], random_state=args.seed
    )
    sub = pd.concat(
        [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    )
    sub["label"] = sub["dx"].map({c: i for i, c in enumerate(CLASES)})

    # 5. Redimensionar (recorte central para no deformar) y guardar
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for image_id in track(sub["image_id"], description="Redimensionando..."):
        with Image.open(rutas[image_id]) as im:
            im = ImageOps.fit(im.convert("RGB"), (args.size, args.size), Image.Resampling.BICUBIC)
            im.save(img_dir / f"{image_id}.jpg", quality=95)

    sub[["image_id", "lesion_id", "dx", "label", "split"]].to_csv(
        out_dir / "metadata.csv", index=False
    )
    (out_dir / "config.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()} | {"cuotas": cuotas}, indent=2)
    )

    # 6. Resumen
    tabla = Table(title=f"Subconjunto HAM10000 ({len(sub)} imágenes)")
    for col in ["Clase", "Original", "% orig.", "Subconj.", "% subc.", "Train", "Val", "Test"]:
        tabla.add_column(col, justify="right")
    por_split = sub.groupby(["dx", "split"]).size().unstack(fill_value=0)
    for c in CLASES:
        tabla.add_row(
            c,
            str(conteos[c]),
            f"{100 * conteos[c] / conteos.sum():.1f}",
            str(cuotas[c]),
            f"{100 * cuotas[c] / len(sub):.1f}",
            *(str(por_split.loc[c, s]) for s in ["train", "val", "test"]),
        )
    console.print(tabla)
    rho_orig = conteos.max() / conteos.min()
    rho_sub = max(cuotas.values()) / min(cuotas.values())
    console.print(f"Ratio de desbalanceo ρ: original {rho_orig:.1f} → subconjunto {rho_sub:.1f}")
    console.print(f"[green]Guardado en {out_dir}[/green]")


if __name__ == "__main__":
    main()
