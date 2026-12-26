# Report Draft - Face Mask Detection Using YOLO26

## 1. Summary

This project detects faces and classifies mask status into `with_mask` and `without_mask` with YOLO26s. The derived dataset was cleaned, group split with seed 42, and checked for known leakage before training. The baseline was selected on validation and evaluated once on the held-out test set.

## 2. Data preparation

The cleaned dataset contains 756 images and 3,168 objects. The frozen split contains 529 train images, 114 validation images, and 113 test images. The class mapping is `with_mask=0` and `without_mask=1`. Ninety-seven images containing `mask_weared_incorrect` were excluded. Ten reviewed right-boundary boxes were corrected. The original files under `data/raw/` were preserved.

## 3. Training and model selection

Baseline training used original images. The CLAHE experiment applied local contrast equalization to the luminance channel. Both methods used the same split and seed.

| Method | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.9385 | 0.9015 | 0.9196 | 0.9031 | 0.6374 |
| CLAHE | 0.9386 | 0.9037 | 0.9208 | 0.8852 | 0.6322 |

The selected checkpoint is the baseline `best.pt`, with image size 640, confidence 0.25, inference IoU 0.70, and matching IoU 0.50. SHA-256 is `6e38a45a53f1cd86e01b6e9584930b7bd15f3b1b50aee69dde1a4a9ee735e5fb`.

## 4. Test evaluation

| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| with_mask | 0.9158 | 0.8842 | 0.8997 | 0.9320 | 0.6499 |
| without_mask | 0.8452 | 0.8987 | 0.8712 | 0.9148 | 0.5979 |
| Overall | 0.9034 | 0.8866 | 0.8949 | 0.9234 | 0.6239 |

The model produced 55 false negatives and 46 false positives under the IoU 0.50 matching protocol. The error analysis covers missed detections, background predictions, duplicate predictions, class errors, and localization errors. Mean processing time was 21.64 ms per image, or about 46.22 FPS on the Kaggle GPU.

## 5. Streamlit prototype

The prototype supports image, video, and webcam input. It loads the selected baseline checkpoint and verifies its SHA-256 before inference. External image and video demos illustrate usage and are excluded from accuracy calculations.

## 6. Limitations

The dataset source and license metadata are not fully verified. Hash and near-duplicate checks cannot prove that all subjects, videos, and sessions are independent. Baseline and CLAHE were each run once with seed 42, so the comparison does not establish stability across multiple seeds. The dataset, checkpoint, and Kaggle logs are excluded from Git because of size and artifact handling rules. The final report should link to the corresponding private Kaggle runs.

## 7. Traceability

- NB01: `qgdong/cs406-mask-preparation-v2`, exported YOLO dataset.
- NB02: `qgdong/cs406-mask-training`, baseline selected on validation.
- NB03: `qgdong/cs406-mask-evaluation`, test evaluation and external inference.
- Source notebooks: `notebooks/01_data_preparation_v2.ipynb`, `notebooks/02_training_and_experiments.ipynb`, `notebooks/03_final_evaluation_and_inference.ipynb`.
