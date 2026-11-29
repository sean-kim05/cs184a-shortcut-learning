"""Load the Kermany and RSNA images, resize to 224x224 grayscale uint8, build a patient-grouped stratified
validation split, and save compact .npz files (images, labels, file names, patient ids).

Usage: python data_prep.py --kermany DIR --rsna-dir DIR --rsna-sample CSV
"""
import argparse, os, re, glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from common import DATA_DIR, IMG


def patient_id(fname, label):
    b = os.path.basename(fname)
    if label == 1:                                   # person1372_bacteria_3499.jpeg
        return "P" + re.match(r"person(\d+)_", b).group(1)
    m = re.match(r"(NORMAL2-)?IM-(\d+)-", b)         # IM-0115-0001.jpeg / NORMAL2-IM-1049-0001.jpeg
    return ("N2-" if m.group(1) else "N-") + m.group(2)


def load_img(path):
    im = Image.open(path).convert("L").resize((IMG, IMG), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def kermany(root, out):
    for split in ("train", "test"):
        files, labels = [], []
        for lab, cls in enumerate(("NORMAL", "PNEUMONIA")):
            fs = sorted(glob.glob(os.path.join(root, split, cls, "*.jpeg")))
            files += fs; labels += [lab] * len(fs)
        labels = np.array(labels)
        imgs = np.stack([load_img(f) for f in files])
        pids = np.array([patient_id(f, l) for f, l in zip(files, labels)])
        names = np.array([os.path.basename(f) for f in files])
        subtype = np.array(["normal" if l == 0 else ("virus" if "virus" in n else "bacteria") for n, l in zip(names, labels)])
        if split == "test":
            np.savez_compressed(os.path.join(out, "test.npz"), imgs=imgs, labels=labels, names=names, pids=pids, subtype=subtype)
            print("test", imgs.shape, np.bincount(labels))
            continue
        # 10% patient-grouped, label-stratified validation split (no patient in both train and val)
        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=184)
        tr_idx, va_idx = next(sgkf.split(imgs, labels, groups=pids))
        for nm, idx in (("train", tr_idx), ("val", va_idx)):
            np.savez_compressed(os.path.join(out, f"{nm}.npz"), imgs=imgs[idx], labels=labels[idx], names=names[idx],
                                pids=pids[idx], subtype=subtype[idx])
            print(nm, imgs[idx].shape, np.bincount(labels[idx]), "patients", len(set(pids[idx])))
        # also save the original-resolution file sizes summary for the report
        sizes = [Image.open(f).size for f in files]
        np.save(os.path.join(out, "train_orig_sizes.npy"), np.array(sizes))


def rsna(dcm_dir, sample_csv, out):
    import pydicom
    df = pd.read_csv(sample_csv)
    imgs, ages, sexes, views = [], [], [], []
    for pid in df.patientId:
        ds = pydicom.dcmread(os.path.join(dcm_dir, f"{pid}.dcm"))
        a = ds.pixel_array.astype(np.float32)
        a = (a - a.min()) / max(a.max() - a.min(), 1) * 255
        imgs.append(np.asarray(Image.fromarray(a.astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR)))
        ages.append(int(getattr(ds, "PatientAge", -1) or -1)); sexes.append(str(getattr(ds, "PatientSex", "")))
        views.append(str(getattr(ds, "ViewPosition", "")))
    np.savez_compressed(os.path.join(out, "rsna.npz"), imgs=np.stack(imgs), labels=df.label.values,
                        names=df.patientId.values, ages=np.array(ages), sexes=np.array(sexes), views=np.array(views),
                        rsna_class=df.rsna_class.values)
    print("rsna", len(imgs), np.bincount(df.label.values), "median age", np.median(ages))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kermany", default=os.path.join(DATA_DIR, "kermany"))
    ap.add_argument("--rsna-dir", default=os.path.join(DATA_DIR, "Baldezo313_rsna_pneumonia_detection",
                                                       "rsna-pneumonia-dataset", "stage_2_train_images"))
    ap.add_argument("--rsna-sample", default=os.path.join(DATA_DIR, "rsna_sample.csv"))
    a = ap.parse_args()
    out = os.path.join(DATA_DIR, "prepped"); os.makedirs(out, exist_ok=True)
    kermany(a.kermany, out)
    rsna(a.rsna_dir, a.rsna_sample, out)
