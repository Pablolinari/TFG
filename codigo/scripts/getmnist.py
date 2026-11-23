import os
import numpy as np
from PIL import Image
import medmnist
from medmnist import DermaMNIST
from medmnist import ChestMNIST

output_dir = "../data/dermaMNIST"
os.makedirs(output_dir, exist_ok=True)

splits = ['train', 'val', 'test']

for split in splits:
    print(f"Descargando y procesando la partición: {split}...")
    
    # Descargar el dataset (download=True se encarga de todo)
    dataset = DermaMNIST(split=split, download=True,size=224)
    
    split_dir = os.path.join(output_dir, split)
    os.makedirs(split_dir, exist_ok=True)
    
    for idx in range(len(dataset)):
        img, label = dataset[idx]
        
        class_label = str(label[0] if isinstance(label, np.ndarray) else label)
        
        class_dir = os.path.join(split_dir, f"clase_{class_label}")
        os.makedirs(class_dir, exist_ok=True)
        
        img_path = os.path.join(class_dir, f"{idx}.png")
        
        if isinstance(img, Image.Image):
            img.save(img_path)
        else:
            # Por si acaso viene como numpy array
            Image.fromarray(np.uint8(img)).save(img_path)

