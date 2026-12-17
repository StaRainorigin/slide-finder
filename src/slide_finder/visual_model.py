import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


RESNET_MODES = ("exp01_direct", "exp02_plain", "exp03_classroom")
DINO_MODES = ("dinov2_direct", "dinov2_classroom")
VISUAL_MODES = (*RESNET_MODES, *DINO_MODES)
IMAGE_SIZE = (384, 256)
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def image_tensor(image, size=IMAGE_SIZE):
    image = image.resize(size, Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    return (pixels - MEAN) / STD


class FrozenResNet(nn.Module):
    image_size = IMAGE_SIZE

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


class FrozenDINOv2(nn.Module):
    image_size = (378, 224)
    patch_size = 14
    feature_dim = 7 * 384

    def __init__(self, *, pretrained=True):
        super().__init__()
        from timm import create_model

        self.backbone = create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                                     img_size=self.image_size[::-1], num_classes=0)
        self.backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        tokens = self.backbone.forward_features(images)
        rows, cols = (side // self.patch_size for side in self.image_size[::-1])
        patches = tokens[:, 1:].transpose(1, 2).reshape(len(images), -1, rows, cols)
        pooled = F.adaptive_avg_pool2d(patches, (2, 3)).flatten(2).transpose(1, 2)
        # 将 CLS 与每个空间区域各自归一化，避免特征范数决定各区域权重。
        features = F.normalize(torch.cat((tokens[:, :1], pooled), dim=1), dim=2)
        return features.flatten(1) * tokens.shape[-1] ** 0.5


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
