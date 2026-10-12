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

class CustomImageDataset(Dataset):
    def __init__(self,metadata_file,img_dir,transfomr=None,target_transform=None) -> None:
        self.img_labels = pd.read_csv(metadata_file)
        self.img_dir = img_dir
        self.transform =transfomr
        self.target_transform = target_transform
    
    def __len__(self):
        return len(self.img_labels)

        

