"""Shared helpers: paths, model definitions, normalisation, metrics."""
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

DATA_DIR = os.environ.get("CXR_DATA", "/home/claude/data")
RUN_DIR = os.environ.get("CXR_RUNS", "/home/claude/runs")
WEIGHTS_DIR = os.environ.get("CXR_WEIGHTS", "/home/claude/weights")
IMG = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

torch.set_num_threads(int(os.environ.get("CXR_THREADS", "2")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast():
    """bf16 mixed precision on either device (CPU AMX or CUDA)."""
    return torch.autocast(DEVICE.type, dtype=torch.bfloat16)


# ---------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """Baseline trained from scratch: 4 conv blocks -> global average pool -> linear."""

    def __init__(self):
        super().__init__()
        layers, c_in = [], 3
        for c_out in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                       nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, pretrained=True):
    if name == "smallcnn":
        return SmallCNN()
    if name == "resnet18":
        m = torchvision.models.resnet18()
        if pretrained:
            m.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, "resnet18-5c106cde.pth"), map_location="cpu"))
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m
    if name == "densenet121":
        m = torchvision.models.densenet121()
        if pretrained:
            sd = torch.load(os.path.join(WEIGHTS_DIR, "densenet121-a639ec97.pth"), map_location="cpu")
            # old torchvision checkpoints use keys like 'norm.1' instead of 'norm1'
            import re
            pat = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$")
            sd = {(pat.sub(lambda mm: mm.group(1) + mm.group(2), k)): v for k, v in sd.items()}
            m.load_state_dict(sd)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
        return m
    raise ValueError(name)


def gradcam_layer(model, name):
    return {"resnet18": lambda m: m.layer4[-1], "densenet121": lambda m: m.features.norm5,
            "smallcnn": lambda m: m.features[-2]}[name](model)


# ---------------------------------------------------------------- data
def to_input(u8):
    """uint8 array/tensor (N,H,W) -> normalised float tensor (N,3,H,W)."""
    x = torch.as_tensor(u8).float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def apply_mask(u8, masks, mode):
    """mode: full | lungs_only | lungs_removed. Masked-out pixels are set to 0 (black)."""
    if mode == "full":
        return u8
    if mode == "lungs_only":
        return u8 * masks.astype(u8.dtype)
    if mode == "lungs_removed":
        return u8 * (1 - masks.astype(u8.dtype))
    raise ValueError(mode)


def load_split(name):
    d = np.load(os.path.join(DATA_DIR, "prepped", f"{name}.npz"), allow_pickle=True)
    out = {k: d[k] for k in d.files}
    mpath = os.path.join(DATA_DIR, "prepped", f"{name}_masks.npz")
    if os.path.exists(mpath):
        out["masks"] = np.load(mpath)["masks"]
    return out


@torch.no_grad()
def predict(model, u8, bs=64):
    model.eval()
    out = []
    for i in range(0, len(u8), bs):
        x = to_input(u8[i:i + bs]).to(DEVICE, memory_format=torch.channels_last)
        with autocast():
            out.append(torch.sigmoid(model(x).float()).squeeze(1).cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- metrics
def tune_threshold(y, p):
    """Threshold maximising Youden's J (sensitivity + specificity - 1) on validation."""
    cands = np.unique(np.round(p, 4))
    best_t, best_j = 0.5, -1
    for t in cands:
        pred = p >= t
        sens = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best_j:
            best_j, best_t = sens + spec - 1, t
    return float(best_t)


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=(tp + tn) / len(y), sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                f1=f1_score(y, pred, zero_division=0), auc=roc_auc_score(y, p), threshold=t,
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn), n=int(len(y)))


def bootstrap_auc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
