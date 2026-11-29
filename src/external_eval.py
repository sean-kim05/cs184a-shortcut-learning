"""External test on the RSNA Pneumonia Detection Challenge sample (adult, different hospital system), with no
retraining or threshold re-tuning. RSNA 'Lung Opacity' -> pneumonia (1), 'Normal' -> normal (0); the ambiguous
'No Lung Opacity / Not Normal' class is excluded at sampling time. Writes runs/results_rsna.json.

Usage: python external_eval.py
"""
import json, os
import numpy as np
import torch
from common import DEVICE, build_model, load_split, apply_mask, predict, metrics, bootstrap_auc, RUN_DIR


def main():
    rs = load_split("rsna"); y = rs["labels"]
    rk = json.load(open(os.path.join(RUN_DIR, "results_kermany.json")))
    best = rk["best_arch"]; out = {"n": int(len(y)), "pos": int(y.sum()), "models": {}}
    runs = [(arch, "full", rk["classifiers"][arch]["full"]["threshold"]) for arch in rk["classifiers"]]
    if rk["lungs_only_trained"]:
        runs.append((best, "lungs_only", rk["lungs_only_trained"]["full"]["threshold"]))
    for arch, mode, t in runs:
        m = build_model(arch, pretrained=False)
        m.load_state_dict(torch.load(os.path.join(RUN_DIR, f"{arch}_{mode}.pt"), map_location="cpu"))
        m = m.to(DEVICE, memory_format=torch.channels_last).eval()
        r = {}
        for variant in ("full", "lungs_only", "lungs_removed"):
            p = predict(m, apply_mask(rs["imgs"], rs["masks"], variant))
            met = metrics(y, p, t); met["auc_ci"] = bootstrap_auc(y, p); met["mean_prob"] = float(p.mean())
            r[variant] = met
            np.save(os.path.join(RUN_DIR, f"pred_{arch}_{mode}_on_rsna_{variant}.npy"), p)
        out["models"][f"{arch}_{mode}"] = r
        print(arch, mode, {k: round(v["auc"], 4) for k, v in r.items()}, flush=True)
    ages = rs["ages"]; out["age_median"] = float(np.median(ages)); out["age_range"] = [int(ages.min()), int(ages.max())]
    out["views"] = {v: int((rs["views"] == v).sum()) for v in np.unique(rs["views"])}
    frac = rs["masks"].mean(axis=(1, 2)); out["lung_area_frac_mean"] = float(frac.mean())
    json.dump(out, open(os.path.join(RUN_DIR, "results_rsna.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
