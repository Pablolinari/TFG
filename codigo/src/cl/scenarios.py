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
    def calculate_mask(self,classes,ds):
        mask = torch.zeros(len(ds.classes),dtype=torch.bool)
        for c in classes:
            idx = ds.class_to_idx[c]
            mask[idx]=True
        return mask


    def __init__(
        self,
        classes,
        trainds: MedImageDataset,
        valds: MedImageDataset,
        testds: MedImageDataset,
    ) -> None:
        self.id = id
        self.mask =calculate_mask(self,classes,ds) 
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


class TaskIncrementalSc:
    def __init__(
        self,
        tasks: list,
    ) -> None:

        self.tasks = tasks
        self.n_tasks = len(tasks)

    def get_all_tasks(self):
        return list(enumerate(self.tasks))

    def get_task(self, idx):
        if idx >= 0 and idx < len(self.tasks):
            return idx, self.tasks[idx]
        else:
            return None


class DomainIncrementalSc:
    def __init__(
        self,
        tasks: list,
    ) -> None:

        self.tasks = tasks
        self.n_tasks = len(tasks)

    def get_all_tasks(self):
        return list(enumerate(self.tasks))

    def get_task(self, idx):
        if idx >= 0 and idx < len(self.tasks):
            return idx, self.tasks[idx]
        else:
            return None
