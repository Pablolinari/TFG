from pathlib import Path

import pandas as pd

# Rutas relativas a la ubicación de este script (codigo/scripts/), no al
# directorio desde el que se ejecute.
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "ODIR5K" / "raw"

df = pd.read_csv(RAW_DIR / "full_df.csv")

df.drop(
    columns=["Left-Fundus", "Right-Fundus", "N", "D", "G", "C", "A", "H", "M", "O", "filepath"],
    inplace=True,
)
filename_col = df.pop("filename")
label_col = df.pop("labels")

df.insert(1,"filename",filename_col)
df.insert(2,"labels",label_col)
df['filename'] = df['filename'].str.removesuffix('.jpg')
df.to_csv(RAW_DIR / "prepared.csv", index=False)
