import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def crear_resnet(num_classes=12, preentrenada=False):
    pesos = ResNet18_Weights.IMAGENET1K_V1 if preentrenada else None
    red = resnet18(weights=pesos)
    red.fc = nn.Linear(red.fc.in_features, num_classes)
    return red
