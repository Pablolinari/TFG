"""Funciones de pérdida para datasets desbalanceados"""

import torch
from torch import nn


class FocalLoss(nn.Module):
    """sacada de https://arxiv.org/pdf/1708.02002  son la adaptación
    para multiclase y softmax"""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        ## p_t se calcula sin pesos: es la probabilidad real de la clase correcta
        log_pt = -nn.functional.cross_entropy(logits, target, reduction="none")
        pt = log_pt.exp()
        ## la cross entropy si lleva los pesos de clase
        ce = nn.functional.cross_entropy(
            logits, target, weight=self.weight, reduction="none"
        )
        return ((1 - pt) ** self.gamma * ce).mean()


class ClassBalancedLoss(nn.Module):
    """de https://arxiv.org/pdf/1901.05555"""

    # beta tiene valor 0,999 en el paper y va bien
    def __init__(self, samples_per_class: torch.Tensor, beta: float = 0.999):
        super().__init__()
        self.beta = beta
        self.n = samples_per_class

    def forward(self, logits, target):
        effective_number = (1 - self.beta**self.n) / (1 - self.beta)
        weights = 1 / effective_number
        weights = weights * (len(self.n)) / weights.sum()

        return nn.functional.cross_entropy(logits, target, weight=weights)
