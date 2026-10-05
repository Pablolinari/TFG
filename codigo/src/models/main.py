import torch, torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

num_classes = 8

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features,num_classes) 


w = model.conv1.weight.data.sum(dim=1, keepdim=True)     # promediar canales RGB
model.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
model.conv1.weight.data = w

