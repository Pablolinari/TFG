"""Archivo para implementar los distintos escenarios de CL"""

import numpy as np
import torch
from data import MedImageDataset
from torch.utils.data import Subset


class Task:
    def create_subset(self, classes, ds):
        cls = []
        for c in classes:
            cls.append(ds.class_to_idx[c])
        idx = np.flatonzero(np.isin(trainds.labels()), cls)
        return Subset(ds, idx.tolist())

    def __init__(
        self,
        id: int,
        classes,
        trainds: MedImageDataset,
        valds: MedImageDataset,
        testds: MedImageDataset,
    ) -> None:
        self.id = id
        clssidx = trainds.class_to_idx[classes]
        self.classes = classes
        self.trainds = self.create_subset(classes, trainds)
        self.testnds = self.create_subset(classes, testds)
        self.valds = self.create_subset(classes, valds)

    def class_weights(self, power: float = 1.0) -> torch.Tensor:
  
        ds = self.trainds.dataset
        labels = ds.labels()[self.trainds.indices]
        counts = np.bincount(labels, minlength=len(ds.classes))

        weights = np.zeros(len(ds.classes))
        present = counts > 0
        weights[present] = (len(labels) / (present.sum() * counts[present])) ** power
        return torch.tensor(weights, dtype=torch.float32)


class Scenario: 
    def __init__(self,tasks:list,clss,) -> None:

        self.tasks=tasks
        self.classes = clss
        n_classes =len(self.classes)

        

