import os
import numpy as np
from PIL import Image
import medmnist
from medmnist import DermaMNIST
from medmnist import ChestMNIST

# Definir la carpeta de salida
output_dir = "../data/dermaMNIST"
os.makedirs(output_dir, exist_ok=True)

# DermaMNIST tiene 3 particiones estándar: train, val y test
splits = ['train', 'val', 'test']

for split in splits:
    print(f"Descargando y procesando la partición: {split}...")
    
    # Descargar el dataset (download=True se encarga de todo)
    dataset = DermaMNIST(split=split, download=True,size=224)
    
    split_dir = os.path.join(output_dir, split)
    os.makedirs(split_dir, exist_ok=True)
    
    # Recorrer cada imagen del dataset
    for idx in range(len(dataset)):
        img, label = dataset[idx]
        
        # El label viene como un arreglo numpy con un solo elemento (ej. [3])
        class_label = str(label[0] if isinstance(label, np.ndarray) else label)
        
        # Crear subcarpeta para cada clase dentro del split
        class_dir = os.path.join(split_dir, f"clase_{class_label}")
        os.makedirs(class_dir, exist_ok=True)
        
        # Guardar la imagen en formato PNG
        img_path = os.path.join(class_dir, f"{idx}.png")
        
        # Si 'img' ya es una imagen PIL, la guardamos directamente
        if isinstance(img, Image.Image):
            img.save(img_path)
        else:
            # Por si acaso viene como numpy array
            Image.fromarray(np.uint8(img)).save(img_path)

print(f"¡Listo! Todas las imágenes se han guardado en la carpeta '{output_dir}'.")
