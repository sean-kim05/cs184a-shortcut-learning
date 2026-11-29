"""Train the from-scratch baseline CNN or fine-tune ImageNet-pretrained ResNet-18 / DenseNet-121.
Class-weighted BCE loss, Adam, early stopping on validation loss, bf16 autocast on CPU.
Saves the best checkpoint (lowest val loss) and a JSON training log.

Usage: python train.py --model resnet18 [--mode full|lungs_only] [--epochs 10] [--lr 1e-4]
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from common import build_model, load_split, apply_mask, to_input, predict, RUN_DIR, DEVICE, autocast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tag = f"{a.model}_{a.mode}"
    os.makedirs(RUN_DIR, exist_ok=True)

    tr, va = load_split("train"), load_split("val")
    xtr = apply_mask(tr["imgs"], tr.get("masks"), a.mode)
    xva = apply_mask(va["imgs"], va.get("masks"), a.mode)
    ytr, yva = tr["labels"].astype(np.float32), va["labels"]

    model = build_model(a.model, pretrained=(a.model != "smallcnn")).to(DEVICE, memory_format=torch.channels_last)
    pos_weight = torch.tensor([(ytr == 0).sum() / (ytr == 1).sum()])   # ~0.35: up-weights the minority (normal) class
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
                     T.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True)])

    log, best, bad = [], 1e9, 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(xtr)); tl = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            x = to_input(xtr[idx])
            x = torch.stack([aug(xi) for xi in x]).to(DEVICE, memory_format=torch.channels_last)
            y = torch.from_numpy(ytr[idx]).to(DEVICE)
            with autocast():
                out = model(x).float().squeeze(1)
            loss = crit(out, y)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(idx)
        pva = predict(model, xva)
        eps = 1e-6
        w = np.where(yva == 1, pos_weight.item(), 1.0)
        vl = float(np.mean(-w * (yva * np.log(pva + eps) + (1 - yva) * np.log(1 - pva + eps))))
        from sklearn.metrics import roc_auc_score
        vauc = roc_auc_score(yva, pva)
        log.append(dict(epoch=ep + 1, train_loss=tl / len(xtr), val_loss=vl, val_auc=vauc, sec=time.time() - t0))
        print(tag, log[-1], flush=True)
        if vl < best:
            best, bad = vl, 0
            torch.save(model.state_dict(), os.path.join(RUN_DIR, f"{tag}.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True); break
    json.dump(dict(args=vars(a), log=log, best_val_loss=best, pos_weight=pos_weight.item()),
              open(os.path.join(RUN_DIR, f"{tag}_train.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
