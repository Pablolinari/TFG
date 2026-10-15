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

    def __len__(self):

        return len(self.img_labels)

    def __getitem__(self, index):
        img_path = os.path.join(
            self.img_dir, self.img_labels.iloc[index, 0]
        )  ## cambiar dependiendo del csv
        image = decode_image(img_path)
        label = self.img_labels.iloc[index, 1]  ## cambiar numeros dependiendo del csv

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label

    ## TODO: cosas que añadir a la clase
    ##
    ## En __init__:
    ##  - corregir el nombre del parametro `transfomr` -> `transform`
    ##  - self.classes: lista ordenada con los nombres de las clases
    ##    (p. ej. sorted(self.img_labels["dx"].unique()))
    ##  - self.class_to_idx: diccionario nombre de clase -> entero
    ##    ({"akiec": 0, "bcc": 1, ...}), para que la etiqueta que devuelve
    ##    __getitem__ sea un entero y no un string
    ##  - self.targets: lista con todas las etiquetas ya como enteros, sin
    ##    cargar imagenes. Es la convencion de torchvision y la usan los
    ##    samplers y las librerias de aprendizaje continuo para partir en tareas
    ##
    ## En __getitem__:
    ##  - acceder a las columnas por nombre en vez de por posicion
    ##    (iloc[index]["image_id"], iloc[index]["dx"]) y añadir la extension
    ##    ".jpg" si el csv no la trae
    ##  - devolver la etiqueta como entero usando self.targets[index]
    ##
    ## Metodos nuevos:
    ##  - class_counts(): numero de muestras por clase, para medir el desbalanceo
    ##  - class_weights(): pesos inversos a la frecuencia de cada clase, para
    ##    CrossEntropyLoss(weight=...) o para el WeightedRandomSampler
    ##  - indices_de_clases(clases): indices de las muestras que pertenecen a
    ##    las clases dadas; junto con torch.utils.data.Subset sirve para montar
    ##    las tareas del escenario continuo
    ##  - get_metadata(index): devuelve la fila completa del csv (edad, sexo,
    ##    localizacion, lesion_id), para interpretabilidad y analisis de errores
    ##  - __repr__(): que print(dataset) muestre tamaño y reparto por clases
    ##
    ## Lo que NO va aqui:
    ##  - las distancias interclase: van en un modulo aparte (p. ej. metrics.py)
    ##    como funciones que reciben embeddings y etiquetas, no el dataset
    ##  - el split train/val/test: va en el script de split, y hay que hacerlo
    ##    por lesion_id y no por imagen para que no haya fuga entre particiones

    ##  - class_counts(): numero de muestras por clase, para medir el desbalanceo
    def class_counts(self):
        return 0

    ##  - class_weights(): pesos inversos a la frecuencia de cada clase, para
    ##    CrossEntropyLoss(weight=...) o para el WeightedRandomSampler
    def class_weights(self):

        return 0

    ##  - indices_de_clases(clases): indices de las muestras que pertenecen a
    ##    las clases dadas; junto con torch.utils.data.Subset sirve para montar
    ##    las tareas del escenario continuo
    def indx_of_classes(self, clases):
        return 0

    ##  - get_metadata(index): devuelve la fila completa del csv (edad, sexo,
    ##    localizacion, lesion_id), para interpretabilidad y analisis de errores
    def get_metadata(self, index):
        return 0

    ##  - __repr__(): que print(dataset) muestre tamaño y reparto por clases
    ##def __repr__(self):
    ##retrun 0
