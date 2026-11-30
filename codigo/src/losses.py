"""Funciones de pérdida para datasets desbalanceados"""

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Focal loss (Lin et al. 2017).

    Multiplica la cross entropy por (1 - p_t)^gamma, donde p_t es la
    probabilidad que el modelo da a la clase correcta. Los ejemplos fáciles
    (p_t cerca de 1, casi siempre de la clase mayoritaria) pesan casi 0 y el
    entrenamiento se centra en los difíciles. Con gamma=0 es la cross entropy.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        ## p_t se calcula sin pesos: es la probabilidad real de la clase correcta
        log_pt = -F.cross_entropy(logits, target, reduction="none")
        pt = log_pt.exp()
        ## la cross entropy si lleva los pesos de clase (si se pasan)
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        return ((1 - pt) ** self.gamma * ce).mean()
