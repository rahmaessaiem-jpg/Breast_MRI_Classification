import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

CLASSES = ['ACR2', 'ACR3', 'ACR4', 'ACR5']
SIZE = 224
PHASES = (0, 2, 7)

def load_gray(source):
    im = source if isinstance(source, Image.Image) else Image.open(source)
    im = im.convert('L')
    im = ImageOps.pad(im, (max(im.size),) * 2, color=0)
    return np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.int16)

def make_input(pre, early, late):
    """Three grayscale arrays -> uint8 array (3, SIZE, SIZE)."""
    x = np.stack([pre, 128 + (early - pre), 128 + (late - early)])
    return np.clip(x, 0, 255).astype(np.uint8)

def normalize(x):
    return (x.float() / 255.0 - 0.5) / 0.25

def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))

class SliceModel(nn.Module):
    """One prediction per slice; a breast is the mean of its slice probabilities."""
    def __init__(self, features, channels):
        super().__init__()
        self.features = features
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(channels, len(CLASSES)))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))

    def breast_probs(self, bag):
        p = torch.cat([self(b).softmax(1) for b in bag.split(64)])
        return p.mean(0)

class AttentionHead(nn.Module):
    """Learns which slices of a breast matter (gated attention MIL)."""
    def __init__(self, dim=512, hidden=64):
        super().__init__()
        self.v = nn.Linear(dim, hidden)
        self.u = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(dim, len(CLASSES))

    def forward(self, z):
        a = self.w(torch.tanh(self.v(z)) * torch.sigmoid(self.u(z))).softmax(0)
        return self.out(self.drop((a * z).sum(0))), a.squeeze(1)

class MILModel(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.mil = AttentionHead()

    def breast_probs(self, bag):
        z = torch.cat([self.features(b).mean(dim=(2, 3)) for b in bag.split(64)])
        return self.mil(z)[0].softmax(0)

def resnet_features(pretrained):
    from torchvision import models
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    features = nn.Sequential(*list(models.resnet18(weights=weights).children())[:-2])
    for p in features.parameters():
        p.requires_grad = False
    return features

def build_model(name, pretrained=True):
    if name == 'cnn_scratch':
        f = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                          conv_block(64, 128), conv_block(128, 192))
        return SliceModel(f, 192)
    if name == 'resnet18_frozen':
        return SliceModel(resnet_features(pretrained), 512)
    if name == 'resnet18_attention_mil':
        return MILModel(resnet_features(pretrained))
    raise ValueError(name)


def gradcam(model, bag, class_id):
    """
    Grad-CAM for the breast-level Attention MIL prediction.
    Returns the selected slice and its heatmap.
    """
    model.eval()

    if not isinstance(model, MILModel):
        raise ValueError("This function is designed for MILModel.")

    # Select the slice with the highest attention
    with torch.no_grad():
        z = torch.cat([
            model.features(b).mean(dim=(2, 3))
            for b in bag.split(64)
        ])

        _, attention = model.mil(z)
        best = int(attention.argmax().item())

    # Enable gradients for the selected slice
    x = bag[best:best + 1].detach().clone().requires_grad_(True)

    with torch.enable_grad():
        maps = model.features(x)
        pooled = maps.mean(dim=(2, 3))

        # Extract features for all slices
        with torch.no_grad():
            z_all = torch.cat([
                model.features(b).mean(dim=(2, 3))
                for b in bag.split(64)
            ])

        # Reinsert the gradient-connected selected slice
        z_all = z_all.clone()
        z_all[best] = pooled.squeeze(0)

        # Run the complete MIL classifier
        logits, _ = model.mil(z_all)

        grads = torch.autograd.grad(
            logits[class_id],
            maps
        )[0]

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * maps).sum(dim=1, keepdim=True).relu()

        cam = F.interpolate(
            cam,
            size=(SIZE, SIZE),
            mode="bilinear",
            align_corners=False
        )[0, 0]

    cam = cam.detach().cpu().numpy()

    if cam.max() > 0:
        cam /= cam.max()

    return best, cam
