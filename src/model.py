import torch
import torch.nn as nn
import timm

class ClinicalMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim,128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128,256)
        )
    def forward(self,x):
        return self.net(x)

class FusionModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()

        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)

        if "convnext" in backbone:
            dim=768
        elif "efficientnet" in backbone:
            dim=1280
        else:
            dim=1024

        self.img_fc = nn.Linear(dim,256)
        self.clinical = ClinicalMLP(16)

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(256,5)
        )

    def forward(self,img,clin):
        img_feat = self.backbone(img)
        img_feat = self.img_fc(img_feat)

        clin_feat = self.clinical(clin)

        fused = img_feat + clin_feat   # stable fusion

        return self.classifier(fused)