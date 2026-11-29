"""Grad-CAM attribution vs. lung masks. For every test image, compute the Grad-CAM heatmap for the predicted class
and the share of heatmap energy that falls inside the lung mask; compare correct vs. incorrect predictions, and
against the lung-area fraction (what a spatially uniform heatmap would score). Also saves example heatmaps.

Usage: python gradcam_eval.py --arch resnet18 [--mode full]
"""
import argparse, json, os
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from common import DEVICE, build_model, load_split, apply_mask, to_input, gradcam_layer, RUN_DIR


class SignedLogit:
    """Target for a single-logit binary model: +logit explains 'pneumonia', -logit explains 'normal'."""

    def __init__(self, sign):
        self.sign = sign

    def __call__(self, out):
        return self.sign * out[0]


def cams_for(model, arch, u8, preds, bs=16):
    cam = GradCAM(model=model, target_layers=[gradcam_layer(model, arch)])
    out = []
    for i in range(0, len(u8), bs):
        x = to_input(u8[i:i + bs]).to(DEVICE)
        targets = [SignedLogit(1.0 if p else -1.0) for p in preds[i:i + bs]]
        out.append(cam(input_tensor=x, targets=targets))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--mode", default="full", help="which trained model: full or lungs_only")
    a = ap.parse_args()
    te = load_split("test")
    res_k = json.load(open(os.path.join(RUN_DIR, "results_kermany.json")))
    if a.mode == "full":
        t = res_k["classifiers"][a.arch]["full"]["threshold"]
    else:
        t = res_k["lungs_only_trained"]["full"]["threshold"]
    model = build_model(a.arch, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(RUN_DIR, f"{a.arch}_{a.mode}.pt"), map_location="cpu"))
    model = model.to(DEVICE).eval()
    # each model is explained on the input it was trained for: full images, or lungs-only images
    variant = "full" if a.mode == "full" else "lungs_only"
    if a.mode != "full":
        t = res_k["lungs_only_trained"]["lungs_only"]["threshold"]
    p = np.load(os.path.join(RUN_DIR, f"pred_{a.arch}_{a.mode}_on_test_{variant}.npy"))
    pred = (p >= t).astype(int); y = te["labels"]; masks = te["masks"]
    cams = cams_for(model, a.arch, apply_mask(te["imgs"], masks, variant), pred)
    energy = cams.reshape(len(cams), -1).sum(1) + 1e-8
    inside = (cams * masks).reshape(len(cams), -1).sum(1) / energy
    area = masks.reshape(len(masks), -1).mean(1)
    correct = pred == y
    # share of energy in the outer 10% border band and in the top-left/right corners (where text markers sit)
    border = np.ones((224, 224), bool); border[22:-22, 22:-22] = False
    border_share = (cams * border).reshape(len(cams), -1).sum(1) / energy
    out = dict(arch=a.arch, mode=a.mode, input=variant, threshold=t,
               inside_all=float(inside.mean()), inside_correct=float(inside[correct].mean()),
               inside_incorrect=float(inside[~correct].mean()), n_correct=int(correct.sum()),
               n_incorrect=int((~correct).sum()), lung_area_mean=float(area.mean()),
               ratio_inside_to_area=float((inside / np.maximum(area, 1e-6)).mean()),
               border_share_mean=float(border_share.mean()), border_area=float(border.mean()),
               inside_by_cell={f"{n}": float(inside[(y == yy) & (pred == pp)].mean()) if ((y == yy) & (pred == pp)).any() else None
                               for n, yy, pp in (("TN", 0, 0), ("FP", 0, 1), ("FN", 1, 0), ("TP", 1, 1))},
               frac_below_area=float((inside < area).mean()))
    print(out, flush=True)
    json.dump(out, open(os.path.join(RUN_DIR, f"gradcam_{a.arch}_{a.mode}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(RUN_DIR, f"gradcam_{a.arch}_{a.mode}.npz"), cams=cams.astype(np.float16),
                        inside=inside, area=area, pred=pred, prob=p, border_share=border_share)


if __name__ == "__main__":
    main()
