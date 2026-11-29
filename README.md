# Right for the Wrong Reasons? Testing Shortcut Learning in Pediatric Pneumonia Detection
CS 184A/284A, Fall 2026 - Group 46 - Sean Kim (seansk6), Eshaan Punalekar (epunalek)

Repo: https://github.com/sean-kim05/cs184a-shortcut-learning

We train CNN classifiers on the Kermany pediatric chest X-ray set, then test whether the best model's accuracy comes from the lungs or from shortcuts, using Grad-CAM attribution against lung masks, lungs-only / lungs-removed masking, and an external test on the RSNA Pneumonia Detection Challenge set.

## Files (one line each)
- `README.md` - this file.
- `report/FinalReport.pdf` - the final written report.
- `report/CS184A_Group46_Final_Presentation_5min.pptx` - the 5-minute presentation.
- `project.ipynb` - demo notebook: loads the trained ResNet-18 and 12 sample test images, shows predictions with Grad-CAM and in-lung share, and runs the masking test in miniature (about 15 s on a laptop CPU).
- `project.html` - the same notebook with all cell outputs.
- `requirements.txt` - Python dependencies.
- `models/resnet18_full.pt` - trained ResNet-18 weights (ImageNet-initialized, fine-tuned on full Kermany images).
- `data/README.md` - where the full datasets come from and where to put them.
- `data/sample/kermany_test_sample.npz` - 12 Kermany test images (224x224 grayscale) with lung masks, labels and file names.
- `data/sample/full_results_summary.json` - headline numbers from the full offline runs, printed at the end of the notebook.
- `data/rsna_sample.csv` - the 1,000 RSNA patient IDs and labels used as the external test set.
- `src/README.md` - one-line description of each source file.
- `src/common.py` - shared code: models, weight loading, masking, normalization, metrics, threshold tuning, bootstrap CIs.
- `src/data_prep.py` - preprocesses Kermany JPEGs and RSNA DICOMs into arrays and builds the patient-grouped validation split.
- `src/make_masks.py` - lung masks with the TorchXRayVision ChestX-Det PSPNet.
- `src/train.py` - trains the small CNN or fine-tunes ResNet-18 / DenseNet-121 on full or lungs-only images.
- `src/evaluate.py` - test metrics, masking test, lungs-only retrained model, per-subtype sensitivity.
- `src/gradcam_eval.py` - Grad-CAM in-lung and border energy shares for correct vs incorrect predictions.
- `src/external_eval.py` - RSNA external evaluation at the Kermany thresholds.
- `src/make_figures.py` - report figures and extra analyses.
- `src/run_all.sh` - runs the full pipeline end to end.

## Setup
pip install -r requirements.txt, then run project.ipynb top to bottom from this folder. Full datasets are not included (see data/README.md).
