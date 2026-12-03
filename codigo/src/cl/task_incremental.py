from scenarios import TaskIncrementalSc, Task
from data import MedImageDataset, get_transforms, DATASETS
from pathlib import Path
import torch

def train_one_epoch(model,loader,loss_fn,optimizer,device,classes,mask):
    for img,label in loader:
        img,label = img.to(device),label.to(device)

        pred = model(img)

        loss =loss_fn(pred,label)




ROOT = Path(__file__).parents[1]

dataset = DATASETS["HAM10000"]
CSV_DIR = ROOT / dataset["csv_dir"]
IMG_DIR = ROOT / dataset["img_dir"]
get_transforms = dataset["transforms"]

trainds = MedImageDataset(
    CSV_DIR / "train.csv", IMG_DIR, transform=get_transforms(train=True)
)
valds = MedImageDataset(
    CSV_DIR / "val.csv", IMG_DIR, transform=get_transforms(train=False)
)
testds = MedImageDataset(
    CSV_DIR / "test.csv", IMG_DIR, transform=get_transforms(train=False)
)


task1 = Task(["akiec", "bkl"], trainds, valds, testds)
task2 = Task(["mel", "bcc"], trainds, valds, testds)




