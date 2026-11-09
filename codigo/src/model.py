"""Definición de los modelos.

Contiene las arquitecturas de red (backbone + cabeza de clasificación) y las
funciones para construirlas, cargar pesos preentrenados y ampliar la cabeza
cuando llegan clases nuevas. Solo define el modelo: no entrena ni carga datos.
"""
import torchvision.models
from torchvision.models.resnet import resnet18, ResNet18_Weights
from torchvision.models.efficientnet import efficientnet_b0,EfficientNet_B0_Weights
from torch import nn

def build_resnet18(num_classes: int, pretrained:bool=True , freeze_backbone:bool=False)-> nn.Module:
    weights =None 

    if pretrained: 
        weights=ResNet18_Weights.DEFAULT

    model = resnet18(weights=weights)

    if freeze_backbone:
       for p in model.parameters():
           p.requires_grad=False

    ## Sustityuo la cabeza de 100 clases de imageNet por el numero 
    ## de clases que tengo 
    model.fc=nn.Linear(model.fc.in_features,num_classes)

    return model


def build_efficientNet(num_classes:int,pretrained:bool =True,freeze_backbone:bool=False)->nn.Module:
    weights=None

    if pretrained:
        weights= EfficientNet_B0_Weights.DEFAULT
        
    model = efficientnet_b0(weights=weights)
    
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad=False

    in_feat = model.classifier[1].in_features
    model.classifier[1]=nn.Linear(in_feat,num_classes)
    return model
