"""Definición de los modelos.

Contiene las arquitecturas de red (backbone + cabeza de clasificación) y las
funciones para construirlas, cargar pesos preentrenados y ampliar la cabeza
cuando llegan clases nuevas. Solo define el modelo: no entrena ni carga datos.
"""
import pandas as pd 
import torchvision.models
from torchvision.models.resnet import resnet18

model = resnet18(pretrained = True)

model.fc.in_features

