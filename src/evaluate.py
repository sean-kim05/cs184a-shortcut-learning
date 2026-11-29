"""Evaluate trained models: classifier metrics on the fixed 624-image test set (threshold tuned on validation),
the masking stress test (full / lungs-only / lungs-removed), the lungs-only retrained model, and per-subtype
sensitivity. Writes runs/results_kermany.json and runs/preds_*.npz.

Usage: python evaluate.py
"""
import json, os
import numpy as np
import torch
from common import DEVICE, build_model, load_split, apply_mask, predict, tune_threshold, metrics, bootstrap_auc, RUN_DIR

MODES = ("full", "lungs_only", "lungs_removed")


def load_model(arch, mode):
    m = build_model(arch, pretrained=False)
    m.load_state_dict(torch.load(os.path.join(RUN_DIR, f"{arch}_{mode}.pt"), map_location="cpu"))
    return m.to(DEVICE, memory_format=torch.channels_last).eval()


def main():
    va, te = load_split("val"), load_split("test")
    res = {"classifiers": {}, "masking": {}, "lungs_only_trained": {}}
    for arch in ("smallcnn", "resnet18", "densenet121"):
        m = load_model(arch, "full")
        pva = predict(m, va["imgs"]); t = tune_threshold(va["labels"], pva)
        r = {"val_auc": float(__import__("sklearn.metrics").metrics.roc_auc_score(va["labels"], pva))}
        for mode in MODES:
            p = predict(m, apply_mask(te["imgs"], te["masks"], mode))
            met = metrics(te["labels"], p, t); met["auc_ci"] = bootstrap_auc(te["labels"], p)
            r[mode] = met
            np.save(os.path.join(RUN_DIR, f"pred_{arch}_full_on_test_{mode}.npy"), p)
        # sensitivity by pneumonia subtype on full images
        p = np.load(os.path.join(RUN_DIR, f"pred_{arch}_full_on_test_full.npy"))
        for st in ("bacteria", "virus"):
            sel = te["subtype"] == st
            r[f"sens_{st}"] = float((p[sel] >= t).mean())
        res["classifiers"][arch] = r
        print(arch, {k: (round(v["auc"], 4) if isinstance(v, dict) else v) for k, v in r.items()}, flush=True)

    best = max(res["classifiers"], key=lambda a: res["classifiers"][a]["val_auc"])   # chosen on validation only
    res["best_arch"] = best
    lo_path = os.path.join(RUN_DIR, f"{best}_lungs_only.pt")
    if os.path.exists(lo_path):
        m = load_model(best, "lungs_only")
        pva = predict(m, apply_mask(va["imgs"], va["masks"], "lungs_only"))
        t = tune_threshold(va["labels"], pva)
        for mode in MODES:
            p = predict(m, apply_mask(te["imgs"], te["masks"], mode))
            met = metrics(te["labels"], p, t); met["auc_ci"] = bootstrap_auc(te["labels"], p)
            res["lungs_only_trained"][mode] = met
            np.save(os.path.join(RUN_DIR, f"pred_{best}_lungs_only_on_test_{mode}.npy"), p)
        print("lungs-only trained", {k: round(v["auc"], 4) for k, v in res["lungs_only_trained"].items()}, flush=True)

    frac = te["masks"].mean(axis=(1, 2))
    res["test_lung_area_frac"] = dict(mean=float(frac.mean()), min=float(frac.min()), max=float(frac.max()))
    json.dump(res, open(os.path.join(RUN_DIR, "results_kermany.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
