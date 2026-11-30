"""
Dataset y transformaciones
"""

import os

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    train: bool, img_size: int = 224, color_jitter: bool = False
) -> v2.Compose:
    if train:
        geom = [
            v2.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(90),
        ]
        ## en dermatoscopia el color cambia mucho entre equipos
        if color_jitter:
            geom.append(v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1))
    else:
        geom = [v2.Resize(int(img_size * 256 / 224)), v2.CenterCrop(img_size)]

    return v2.Compose(
        [
            *geom,
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_transforms_odir(train: bool, img_size: int = 224) -> v2.Compose:
    if train:
        geom = [
            v2.RandomResizedCrop(img_size, scale=(0.9, 1.0), ratio=(0.95, 1.05)),
            v2.RandomHorizontalFlip(),
            v2.RandomRotation(20),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    else:
        geom = [v2.Resize((img_size, img_size))]

    return v2.Compose(
        [
            *geom,
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class MedImageDataset(Dataset):
    IMAGE_COL = 1  ## columna del csv donde debe estar la imagen
    LABEL_COL = 2  ## columna del csv donde debe estar el label

    def __init__(
        self,
        metadata_file,
        img_dir,
        transform=None,
        target_transform=None,
        classes=None,
    ) -> None:
        super().__init__()
        self.img_labels = pd.read_csv(metadata_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform
        ## si no se pasan las clases se sacan del csv; para val y test hay que
        ## pasar las de train para que los indices coincidan
        if classes is None:
            classes = sorted(
                self.img_labels[self.img_labels.columns[self.LABEL_COL]].unique()
            )
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, index):
        row = self.img_labels.iloc[index]
        img_path = os.path.join(
            self.img_dir, row[self.img_labels.columns[self.IMAGE_COL]] + ".jpg"
        )
        image = decode_image(img_path, mode=ImageReadMode.RGB)
        label = self.class_to_idx[row[self.img_labels.columns[self.LABEL_COL]]]

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label

    def class_counts(self):
        """Número de imágenes de cada clase"""
        return self.img_labels[self.img_labels.columns[self.LABEL_COL]].value_counts()

    def class_weights(self, power: float = 1.0):
        """Peso de cada clase: (N / (K * n_c)) ** power

        power=1 -> frecuencia inversa (lo de siempre)
        power=0.5 -> raiz cuadrada, mas suave
        power=0 -> todos los pesos a 1 (sin pesos)
        """
        counts = self.class_counts().reindex(self.classes).to_numpy()
        w = (len(self) / (len(self.classes) * counts)) ** power
        return torch.tensor(w, dtype=torch.float32)

    def labels(self):
        """Indice de clase de cada imagen, en el orden del dataset"""
        col = self.img_labels.columns[self.LABEL_COL]
        return self.img_labels[col].map(self.class_to_idx).to_numpy()

    def __repr__(self):
        reparto = ", ".join(f"{c}={n}" for c, n in self.class_counts().items())
        return (
            f"{type(self).__name__}(n={len(self)}, "
            f"clases={len(self.classes)}: {reparto})"
        )


## configuracion de cada dataset. Las rutas son relativas a codigo/:
##   csv_dir: carpeta con train.csv, val.csv y test.csv
##   img_dir: carpeta con las imagenes
##   transforms: funcion que devuelve las transformaciones (train=True/False)

## para que sea mas facil cambiar en el train.py
DATASETS = {
    "ODIR5K": {
        "csv_dir": "data/ODIR5K/raw",
        "img_dir": "data/ODIR5K/raw/preprocessed_images",
        "transforms": get_transforms_odir,
    },
    "HAM10000": {
        "csv_dir": "data/HAM10000",
        "img_dir": "data/HAM10000/raw",
        "transforms": get_transforms,
    },
}
