"""Generate lung masks with the TorchXRayVision ChestX-Det PSPNet (union of 'Left Lung' and 'Right Lung'),
run at the model's native 512x512 (or --res) on the original-resolution image, then resized to the 224x224 training grid.
Saves <split>_masks.npz (bool masks) next to the prepped images.

Usage: python make_masks.py train val test rsna
"""
import os, sys, time, glob
import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from PIL import Image
from common import DATA_DIR, IMG, DEVICE, autocast

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def source_path(split, name):
    if split == "rsna":
        return os.path.join(DATA_DIR, "Baldezo313_rsna_pneumonia_detection", "rsna-pneumonia-dataset",
                            "stage_2_train_images", f"{name}.dcm")
    sub = "test" if split in ("test", "smoke") else "train"
    hits = glob.glob(os.path.join(DATA_DIR, "kermany", sub, "*", name))
    return hits[0]


def load_512(path, res=512):
    if path.endswith(".dcm"):
        import pydicom
        a = pydicom.dcmread(path).pixel_array.astype(np.float32)
        a = (a - a.min()) / max(a.max() - a.min(), 1) * 255
        im = Image.fromarray(a.astype(np.uint8))
    else:
        im = Image.open(path).convert("L")
    return np.asarray(im.resize((res, res), Image.BILINEAR), dtype=np.float32) / 255.0


def main(splits, res=512):
    seg = xrv.baseline_models.chestx_det.PSPNet().eval()
    seg.model.to(DEVICE)
    li, ri = seg.targets.index("Left Lung"), seg.targets.index("Right Lung")
    for split in splits:
        d = np.load(os.path.join(DATA_DIR, "prepped", f"{split}.npz"), allow_pickle=True)
        names, masks, t0 = d["names"], [], time.time()
        bs = 8
        for i in range(0, len(names), bs):
            x = torch.from_numpy(np.stack([load_512(source_path(split, n), res) for n in names[i:i + bs]]))[:, None]
            x = ((x.repeat(1, 3, 1, 1) - MEAN) / STD).to(DEVICE)
            with torch.no_grad(), autocast():
                o = seg.model(x).float().cpu()
            lung = torch.maximum(o[:, li], o[:, ri])[:, None]           # logits; >0 means p>0.5
            m = F.interpolate(lung, size=(IMG, IMG), mode="bilinear", align_corners=False)[:, 0] > 0
            masks.append(m.numpy())
            if i % 400 == 0:
                print(split, i, len(names), f"{time.time() - t0:.0f}s", flush=True)
        masks = np.concatenate(masks)
        np.savez_compressed(os.path.join(DATA_DIR, "prepped", f"{split}_masks.npz"), masks=masks)
        frac = masks.mean(axis=(1, 2))
        print(split, f"res={res}", "done", masks.shape, "lung area frac mean %.3f, <5%% area: %d" % (frac.mean(), (frac < 0.05).sum()),
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    # optional --res N (default 512, the model's native size); the training-set masks were made at 384 for speed
    args = sys.argv[1:]
    res = 512
    if "--res" in args:
        i = args.index("--res"); res = int(args[i + 1]); args = args[:i] + args[i + 2:]
    main(args or ["test", "val", "rsna", "train"], res)
