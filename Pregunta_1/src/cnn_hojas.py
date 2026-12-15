import torch.nn as nn

class CNNHojas(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        def bloque(entrada, salida):
            return nn.Sequential(
                nn.Conv2d(entrada, salida, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(salida),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )
        self.features = nn.Sequential(
            bloque(3,32), bloque(32,64), bloque(64,128), bloque(128,256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return self.fc(x.flatten(1))
