#!/bin/bash
# Full experiment pipeline (CPU, bf16). Logs to runs/pipeline.log.
set -e
cd "$(dirname "$0")"
python data_prep.py
python train.py --model smallcnn    --epochs 15 --lr 1e-3
python train.py --model resnet18    --epochs 10 --lr 1e-4
python train.py --model densenet121 --epochs 6  --lr 1e-4
python make_masks.py test val rsna            # 512 px (native)
python make_masks.py train --res 384          # 384 px for speed (IoU 0.92 vs 512 on a 16-image check)
python evaluate.py                            # picks best architecture by validation AUC
BEST=$(python -c "import json;print(json.load(open('$CXR_RUNS/results_kermany.json'))['best_arch'])")
python train.py --model $BEST --mode lungs_only --epochs 10 --lr 1e-4
python evaluate.py
python gradcam_eval.py --arch $BEST --mode full
python gradcam_eval.py --arch $BEST --mode lungs_only
python external_eval.py
echo PIPELINE DONE
