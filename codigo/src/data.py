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
from torchvision.io import decode_image


class HammImageDataset(Dataset):
    def __init__(
        self, metadata_file, img_dir, transform=None, target_transform=None
    ) -> None:
        self.img_labels = pd.read_csv(metadata_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform
        self.clasees = sorted(self.img_labels["dx"].unique())

    def __len__(self):

        return len(self.img_labels)

    def __getitem__(self, index):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[index, 1] + ".jpg")
        ## cambiar dependiendo del csv
        image = decode_image(img_path)
        label = self.img_labels.iloc[index, 2]  ## cambiar numeros dependiendo del csv

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label

    ##  - class_counts(): numero de muestras por clase, para medir el desbalanceo
    def class_counts(self):
        return self.img_labels['dx'].value_counts()

    ##  - class_weights(): pesos inversos a la frecuencia de cada clase, para
    ##    CrossEntropyLoss(weight=...) o para el WeightedRandomSampler
    def class_weights(self):

        return 0

    ##  - indices_de_clases(clases): indices de las muestras que pertenecen a
    ##    las clases dadas; junto con torch.utils.data.Subset sirve para montar
    ##    las tareas del escenario continuo
    def index_of_classes(self, clases):
        return 0

    ##  - get_metadata(index): devuelve la fila completa del csv (edad, sexo,
    ##    localizacion, lesion_id), para interpretabilidad y analisis de errores
    def get_metadata(self, index):
        return self.img_labels.iloc[index]

    ##  - __repr__(): que print(dataset) muestre tamaño y reparto por clases
    ##def __repr__(self):
    ##retrun 0
