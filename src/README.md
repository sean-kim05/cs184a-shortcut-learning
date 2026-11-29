# src/ - team code (one line per file)

- `common.py` - shared code: model definitions (small CNN, ResNet-18/DenseNet-121 heads), ImageNet weight loading, masking, normalization, metrics, threshold tuning, bootstrap CIs.
- `data_prep.py` - loads Kermany JPEGs and RSNA DICOMs, resizes to 224x224, builds the patient-grouped stratified validation split, saves .npz arrays.
- `make_masks.py` - lung masks with the TorchXRayVision ChestX-Det PSPNet (left + right lung), resized to the 224x224 grid.
- `train.py` - trains the baseline CNN or fine-tunes ResNet-18 / DenseNet-121 on full or lungs-only images; saves the best checkpoint and a training log.
- `evaluate.py` - test metrics for all models, masking test (full / lungs-only / lungs-removed), lungs-only retrained model, per-subtype sensitivity.
- `gradcam_eval.py` - Grad-CAM for the predicted class; share of heatmap energy inside the lung mask and in the border band.
- `external_eval.py` - evaluates trained models on the RSNA external sample at their Kermany thresholds, no retraining.
- `make_figures.py` - report figures and extra analyses (ROC, masking bars, Grad-CAM examples, view-stratified RSNA AUC, bootstrap gap CI).
- `run_all.sh` - runs the whole pipeline end to end (set CXR_DATA, CXR_RUNS, CXR_WEIGHTS for your paths).
