import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import os

LABEL_COL = 2
GROUP_COL = 0


def train_test_splitcsv(originalcsv,test_prop, seed=42):
    root = Path(originalcsv).parent
    train_csv = root / "train.csv"
    test_csv = root / "test.csv"

    df = pd.read_csv(originalcsv)
    ntest = test_prop * df.shape[0]
    nsplits = round(1 / test_prop)
    sgfk = StratifiedGroupKFold(n_splits=nsplits, shuffle=True, random_state=seed)
    idxtrain, idxtest = next(sgfk.split(df, df[df.columns[LABEL_COL]], groups=df[df.columns[GROUP_COL]]))

    dftrain = df.iloc[idxtrain].reset_index(drop=True)
    dftest = df.iloc[idxtest].reset_index(drop=True)

    dftrain.to_csv(train_csv, index=False)
    dftest.to_csv(test_csv, index=False)



def split_hamm(testprop,seed=42):
    root = Path(__file__).parents[1] / "data" / "HAM10000"
    csv = root / "HAM10000_metadata.csv"
    img_dir = root / "raw"
    train_csv = os.path.join(root, "train.csv")
    test_csv = os.path.join(root, "test.csv")
    train_test_splitcsv(originalcsv=csv,test_prop=testprop,seed=seed)
    print("split HAMM1000 creado")

def split_odir(testprop,seed=42):
    root = Path(__file__).parents[1] / "data" / "ODIR5K"/ "raw"
    csv = root / "prepared.csv"
    img_dir = root /"preprocessed_images"
    train_csv = os.path.join(root, "train.csv")
    test_csv = os.path.join(root, "test.csv")
    train_test_splitcsv(originalcsv=csv,test_prop=testprop,seed=seed)
    print("split ODIR5k creado")
split_hamm(0.2)
split_odir(0.2)
