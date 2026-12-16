import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


VISUAL_MODES = ("exp01_direct", "exp02_plain", "exp03_classroom")
IMAGE_SIZE = (288, 192)
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def image_tensor(image):
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    return (pixels - MEAN) / STD


class FrozenResNet(nn.Module):
    def __init__(self, *, pretrained=True, global_pool=False):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.backbone.requires_grad_(False).eval()
        self.pool = nn.AdaptiveAvgPool2d((1, 1) if global_pool else (2, 3))
        self.feature_dim = 512 if global_pool else 3072

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        return self.pool(self.backbone(images)).flatten(1)


class ResidualProjectionHead(nn.Module):
    def __init__(self, features=3072, bottleneck=512):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, bottleneck),
            nn.GELU(), nn.Linear(bottleneck, features),
        )
        nn.init.normal_(self.project[-1].weight, std=0.001)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, features):
        return F.normalize(features + self.project(features), dim=1)


def contrastive_loss(original, augmented, slide_ids, tau=0.07):
    if len(set(slide_ids)) != len(slide_ids) or len(slide_ids) != len(original):
        raise ValueError("每个 batch 必须为每个 slide_id 提供恰好一对视图")
    logits = original @ augmented.T / tau
    target = torch.arange(len(original), device=original.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
