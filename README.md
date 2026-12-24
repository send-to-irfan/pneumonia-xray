# Pneumonia Detection from Chest X-rays

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-pneumonia-xray/blob/main/notebooks/train_colab.ipynb)

**Modality:** Chest X-ray
**Dataset:** [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
**Task:** classification

Pneumonia vs normal on paediatric chest radiographs, with a proper re-split (the official val set has only 16 images).

## What this project tries to beat
Most notebooks report on the tiny official test set. Here a stratified re-split protocol with AUC, sensitivity/specificity and Grad-CAM.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | auc=0.9967, accuracy=0.9784, macro_f1=0.9726, balanced_accuracy=0.9720, sensitivity=0.9860, specificity=0.9580 |
| **ours** | convnext_small.fb_in22k_ft_in1k | auc=0.9968, accuracy=0.9784, macro_f1=0.9729, balanced_accuracy=0.9786, sensitivity=0.9782, specificity=0.9790 |

![confusion.png](results/02_pneumonia_xray/confusion.png)
![roc.png](results/02_pneumonia_xray/roc.png)
![curves.png](results/02_pneumonia_xray/curves.png)
![gradcam.png](results/02_pneumonia_xray/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 879 images, single run. Accuracy is identical to the ResNet50 baseline (0.9784) and AUC is 0.9968 vs 0.9967; balanced accuracy (0.9786 vs 0.9720) and specificity (0.979 vs 0.958) are slightly higher. With one split and no confidence intervals this is **not** evidence that the model is better.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- CLAHE preprocessing
- Imbalance handling
- Grad-CAM check that the model looks at lungs not text markers
- Calibration

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
