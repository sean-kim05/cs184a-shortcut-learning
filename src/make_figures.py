"""Build the report figures and the extra analyses (ROC curves, masking bars, Grad-CAM examples and distributions,
RSNA view-stratified AUC, training curves) from the saved predictions in runs/. Writes figs/*.png and
runs/results_extra.json.

Usage: python make_figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from common import load_split, RUN_DIR, bootstrap_auc

FIG = os.environ.get("CXR_FIGS", "/home/claude/figs")
os.makedirs(FIG, exist_ok=True)
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
NAMES = {"smallcnn": "Small CNN", "resnet18": "ResNet-18", "densenet121": "DenseNet-121"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": SUB, "axes.labelcolor": INK,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})
P = lambda name: np.load(os.path.join(RUN_DIR, name))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_examples(te, rs):
    picks = [("Normal", np.where(te["subtype"] == "normal")[0][3], te), ("Bacterial", np.where(te["subtype"] == "bacteria")[0][5], te),
             ("Viral", np.where(te["subtype"] == "virus")[0][2], te),
             ("RSNA normal", np.where(rs["labels"] == 0)[0][1], rs), ("RSNA opacity", np.where(rs["labels"] == 1)[0][4], rs)]
    fig, ax = plt.subplots(2, 5, figsize=(7.2, 3.08))
    for j, (title, i, d) in enumerate(picks):
        img, m = d["imgs"][i], d["masks"][i]
        ax[0, j].imshow(img, cmap="gray"); ax[0, j].contour(m, levels=[0.5], colors=[ORANGE], linewidths=0.9)
        ax[0, j].set_title(("Kermany: " if d is te else "") + title if j < 3 else title, fontsize=7.5, color=INK)
        ax[1, j].imshow(img * m, cmap="gray"); ax[1, j].text(3, 14, "lungs only", color="white", fontsize=6)
        for a in ax[:, j]: a.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.92, wspace=0.04, hspace=0.04)
    save(fig, "fig_examples.png")


def fig_roc(te, rk):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for arch, c in zip(("smallcnn", "resnet18", "densenet121"), (YELLOW, BLUE, AQUA)):
        p = P(f"pred_{arch}_full_on_test_full.npy"); f, t, _ = roc_curve(te["labels"], p)
        ax[0].plot(f, t, color=c, lw=1.6, label=f"{NAMES[arch]} (AUC {roc_auc_score(te['labels'], p):.3f})")
    best = rk["best_arch"]
    for mode, c, lab in (("full", BLUE, "Full image"), ("lungs_only", AQUA, "Lungs only"), ("lungs_removed", ORANGE, "Lungs removed")):
        p = P(f"pred_{best}_full_on_test_{mode}.npy"); f, t, _ = roc_curve(te["labels"], p)
        ax[1].plot(f, t, color=c, lw=1.6, label=f"{lab} (AUC {roc_auc_score(te['labels'], p):.3f})")
    for a, title in zip(ax, ("(a) Classifiers, full test images", f"(b) {NAMES[best]} under masking")):
        a.plot([0, 1], [0, 1], color=SUB, lw=0.8, ls=":")
        a.set_xlabel("False positive rate (1 - specificity)"); a.set_ylabel("True positive rate (sensitivity)")
        a.set_title(title, fontsize=8.5, color=INK, loc="left"); a.legend(loc="lower right", fontsize=7)
        a.set_xlim(-0.01, 1); a.set_ylim(0, 1.01)
    fig.tight_layout(w_pad=2.5); save(fig, "fig_roc.png")


def fig_masking_bars(rk, rr):
    best = rk["best_arch"]
    groups = [("Kermany test", rk["classifiers"][best], rk["lungs_only_trained"]),
              ("RSNA external", rr["models"][f"{best}_full"], rr["models"].get(f"{best}_lungs_only", {}))]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    modes = (("full", "Full image"), ("lungs_only", "Lungs only"), ("lungs_removed", "Lungs removed"))
    for a, (title, orig, lo) in zip(ax, groups):
        x = np.arange(3); w = 0.36
        v1 = [orig[m]["auc"] for m, _ in modes]; v2 = [lo[m]["auc"] for m, _ in modes] if lo else [0] * 3
        b1 = a.bar(x - w / 2 - 0.01, v1, w, color=BLUE, label="Trained on full images")
        b2 = a.bar(x + w / 2 + 0.01, v2, w, color=AQUA, label="Trained on lungs only")
        for bars, vals in ((b1, v1), (b2, v2)):
            for b, v in zip(bars, vals):
                a.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.8, color=INK)
        a.axhline(0.5, color=SUB, lw=0.8, ls=":"); a.text(2.62, 0.505, "chance", fontsize=6.5, color=SUB, ha="right", va="bottom")
        a.set_xticks(x, [l for _, l in modes]); a.set_ylim(0.3, 1.06); a.set_title(title, fontsize=8.5, color=INK, loc="left")
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("ROC-AUC")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.5); save(fig, "fig_masking.png")


def cam_examples(te, arch, mode, name):
    g = np.load(os.path.join(RUN_DIR, f"gradcam_{arch}_{mode}.npz"))
    y, pred, prob, inside = te["labels"], g["pred"], g["prob"], g["inside"]
    conf = np.abs(prob - 0.5)
    cells = [("Correct: pneumonia (TP)", (y == 1) & (pred == 1)), ("Correct: normal (TN)", (y == 0) & (pred == 0)),
             ("Wrong: normal called\npneumonia (FP)", (y == 0) & (pred == 1)), ("Wrong: pneumonia called\nnormal (FN)", (y == 1) & (pred == 0))]
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9))
    chosen = []
    for j, (title, sel) in enumerate(cells):
        idx = np.where(sel)[0]
        if len(idx) == 0:
            for a in ax[:, j]: a.axis("off")
            continue
        i = idx[np.argmax(conf[idx])]   # most confident example in that cell
        chosen.append(int(i))
        ax[0, j].imshow(te["imgs"][i], cmap="gray"); ax[0, j].contour(te["masks"][i], levels=[0.5], colors=[ORANGE], linewidths=0.8)
        ax[0, j].set_title(title, fontsize=7.2, color=INK)
        shown = te["imgs"][i] if mode == "full" else te["imgs"][i] * te["masks"][i]
        ax[1, j].imshow(shown, cmap="gray"); ax[1, j].imshow(g["cams"][i].astype(float), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax[1, j].contour(te["masks"][i], levels=[0.5], colors=["white"], linewidths=0.7)
        ax[1, j].text(3, 218, f"p={prob[i]:.2f}  in-lung {inside[i]*100:.0f}%", color="white", fontsize=6.2,
                      bbox=dict(fc="black", alpha=0.55, lw=0, pad=1.2))
        for a in ax[:, j]: a.axis("off")
    fig.tight_layout(h_pad=0.4, w_pad=0.3); save(fig, name)
    return chosen


def fig_cam_dist(arch):
    g = np.load(os.path.join(RUN_DIR, f"gradcam_{arch}_full.npz")); te = load_split("test")
    correct = g["pred"] == te["labels"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    bins = np.linspace(0, 1, 26)
    ax[0].hist(g["inside"][correct] * 100, bins=bins * 100, color=BLUE, histtype="step", lw=1.8, label=f"Correct (n={correct.sum()})", density=True)
    ax[0].hist(g["inside"][~correct] * 100, bins=bins * 100, color=ORANGE, histtype="step", lw=1.8, label=f"Incorrect (n={(~correct).sum()})", density=True)
    ax[0].axvline(g["area"].mean() * 100, color=INK, ls="--", lw=1)
    ax[0].text(g["area"].mean() * 100 - 1, ax[0].get_ylim()[1] * 0.97, "mean lung area", fontsize=6.5, color=INK, ha="right", va="top")
    ax[0].set_xlim(0, 100)
    ax[0].set_xlabel("Grad-CAM energy inside lungs (%)"); ax[0].set_ylabel("Density"); ax[0].legend(fontsize=6.8, loc="upper right")
    ax[0].set_title("(a) Attribution inside the lung mask", fontsize=8.5, loc="left", color=INK)
    lo_path = os.path.join(RUN_DIR, f"gradcam_{arch}_lungs_only.npz")
    bb = np.linspace(0, 70, 29)
    ax[1].hist(g["border_share"] * 100, bins=bb, color=BLUE, histtype="step", lw=1.8, density=True, label="Trained on full images")
    if os.path.exists(lo_path):
        gl = np.load(lo_path)
        ax[1].hist(gl["border_share"] * 100, bins=bb, color=AQUA, histtype="step", lw=1.8, density=True, label="Trained on lungs only\n(lungs-only input)")
    ba = 100 * (1 - (224 - 44) ** 2 / 224 ** 2)
    ax[1].axvline(ba, color=INK, ls="--", lw=1); ax[1].text(ba + 1, ax[1].get_ylim()[1] * 0.45, f"border area\n({ba:.0f}%)", fontsize=6.5)
    ax[1].set_xlabel("Grad-CAM energy in outer 10% border (%)"); ax[1].legend(fontsize=6.8, loc="upper right"); ax[1].set_ylabel("Density")
    ax[1].set_title("(b) Attribution on the image border", fontsize=8.5, loc="left", color=INK)
    fig.tight_layout(w_pad=2); save(fig, "fig_cam_dist.png")


def fig_training():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for tag, c, lab in (("smallcnn_full", YELLOW, "Small CNN"), ("resnet18_full", BLUE, "ResNet-18"), ("densenet121_full", AQUA, "DenseNet-121")):
        p = os.path.join(RUN_DIR, f"{tag}_train.json")
        if not os.path.exists(p): continue
        log = json.load(open(p))["log"]; e = [r["epoch"] for r in log]
        ax[0].plot(e, [r["val_loss"] for r in log], color=c, lw=1.6, marker="o", ms=3, label=lab)
        ax[1].plot(e, [r["val_auc"] for r in log], color=c, lw=1.6, marker="o", ms=3, label=lab)
    ax[0].set_ylabel("Validation loss (class-weighted BCE)"); ax[1].set_ylabel("Validation ROC-AUC")
    for a in ax: a.set_xlabel("Epoch"); a.legend(fontsize=6.8)
    fig.tight_layout(w_pad=2); save(fig, "fig_training.png")


def extras(rk):
    te, rs = load_split("test"), load_split("rsna")
    out = {"rsna_by_view": {}}
    best = rk["best_arch"]
    for tag in (f"{best}_full", f"{best}_lungs_only"):
        for variant in ("full", "lungs_only"):
            f = os.path.join(RUN_DIR, f"pred_{tag}_on_rsna_{variant}.npy")
            if not os.path.exists(f): continue
            p = np.load(f); r = {}
            for v in ("AP", "PA"):
                s = rs["views"] == v
                r[v] = dict(n=int(s.sum()), pos=int(rs["labels"][s].sum()), auc=float(roc_auc_score(rs["labels"][s], p[s])),
                            ci=bootstrap_auc(rs["labels"][s], p[s]))
            # how well does view position alone predict the label?
            r["view_only_auc"] = float(roc_auc_score(rs["labels"], (rs["views"] == "AP").astype(float)))
            out["rsna_by_view"][f"{tag}|{variant}"] = r
    # DeLong-free paired bootstrap for full vs lungs-removed AUC gap on Kermany test
    rng = np.random.default_rng(1); y = te["labels"]
    pf, pr = P(f"pred_{best}_full_on_test_full.npy"), P(f"pred_{best}_full_on_test_lungs_removed.npy")
    gaps = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        gaps.append(roc_auc_score(y[i], pf[i]) - roc_auc_score(y[i], pr[i]))
    out["gap_full_minus_removed_ci"] = [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]
    json.dump(out, open(os.path.join(RUN_DIR, "results_extra.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    rk = json.load(open(os.path.join(RUN_DIR, "results_kermany.json")))
    te, rs = load_split("test"), load_split("rsna")
    fig_examples(te, rs); fig_training(); fig_roc(te, rk)
    if os.path.exists(os.path.join(RUN_DIR, "results_rsna.json")):
        rr = json.load(open(os.path.join(RUN_DIR, "results_rsna.json"))); fig_masking_bars(rk, rr); extras(rk)
    best = rk["best_arch"]
    if os.path.exists(os.path.join(RUN_DIR, f"gradcam_{best}_full.npz")):
        print("cam examples full", cam_examples(te, best, "full", "fig_gradcam.png"))
        fig_cam_dist(best)
    if os.path.exists(os.path.join(RUN_DIR, f"gradcam_{best}_lungs_only.npz")):
        print("cam examples lungs-only", cam_examples(te, best, "lungs_only", "fig_gradcam_lungsonly.png"))
