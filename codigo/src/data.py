"""Carga y preparación de los datos.

Define los datasets de imágenes médicas (p. ej. HAM10000), sus transformaciones
y los DataLoaders. Aquí va también la partición del dataset en tareas/épocas
para el escenario de aprendizaje continuo y el tratamiento del desbalanceo
entre clases (muestreo, pesos por clase).
"""

import os

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

# Media y desviación típica por canal (RGB) de ImageNet, con píxeles en [0, 1].
# Son las que usaron los backbones preentrenados de torchvision.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool, img_size: int = 224) -> v2.Compose:
    """Transformaciones para un backbone preentrenado en ImageNet.

    Reciben la imagen uint8 [3, H, W] que devuelve `MedImageDataset` y
    producen un tensor float32 [3, img_size, img_size] normalizado.
    - train=True: aumento de datos (recorte aleatorio, volteos y rotaciones;
      las lesiones de piel no tienen orientación privilegiada).
    - train=False: redimensionado y recorte central deterministas.
    """
    if train:
        geom = [
            v2.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(90),
        ]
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
    """Transformaciones para fondo de ojo (ODIR) con backbone de ImageNet.

    Supone imágenes ya preprocesadas (retina recortada y cuadrada), así que
    en lugar de Resize + CenterCrop (que cortaría la periferia de la retina)
    se redimensiona directamente. Aumento de datos más suave que en piel:
    - volteo horizontal (un ojo izquierdo volteado es un ojo derecho plausible),
      sin volteo vertical;
    - rotaciones pequeñas (±20°), no de 90°;
    - recortes que conservan casi toda la retina (scale 0.9–1.0);
    - variación suave de color, porque la iluminación cambia mucho entre
      las cámaras de ODIR.
    """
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
        self, metadata_file, img_dir, transform=None, target_transform=None, classes=None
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
            self.img_dir, row[self.img_labels.columns[self.IMAGE_COL]]+".jpg"
        )
        image = decode_image(img_path, mode=ImageReadMode.RGB)
        label = self.class_to_idx[row[self.img_labels.columns[self.LABEL_COL]]]

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label

    def class_counts(self):
        return self.img_labels[self.img_labels.columns[self.LABEL_COL]].value_counts()

    def class_weights(self):
        """Pesos inversos a la frecuencia de cada clase, en el orden de
        `self.classes`: n_total / (n_clases * n_c). Sirve para
        CrossEntropyLoss(weight=...)."""
        counts = self.class_counts().reindex(self.classes).to_numpy()
        w = len(self) / (len(self.classes) * counts)
        return torch.tensor(w, dtype=torch.float32)

    def sample_weights(self):
        """Peso de cada muestra (el de su clase), para WeightedRandomSampler."""
        idx = self.img_labels[self.img_labels.columns[self.LABEL_COL]].map(self.class_to_idx).to_numpy()
        return self.class_weights()[torch.from_numpy(idx)]

    def index_of_classes(self, clases):
        """Índices posicionales de las muestras cuyas clases están en `clases`;
        con torch.utils.data"""
        mask = self.img_labels[self.img_labels.columns[self.LABEL_COL]].isin(clases).to_numpy()
        return mask.nonzero()[0].tolist()

    def get_metadata(self, index):
        """Fila completa del csv (edad, sexo, localización, lesion_id), para
        interpretabilidad y análisis de errores."""
        return self.img_labels.iloc[index]

    def __repr__(self):
        reparto = ", ".join(f"{c}={n}" for c, n in self.class_counts().items())
        return (
            f"{type(self).__name__}(n={len(self)}, "
            f"clases={len(self.classes)}: {reparto})"
        )


