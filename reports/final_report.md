# Face Mask Detection Using YOLO26s

## Abstract

This project develops an object detection system that locates faces and classifies mask status into two classes, `with_mask` and `without_mask`. The workflow covers data audit, approved cleaning, group-aware splitting, YOLO annotation export, YOLO26s training, validation experiments, held-out test evaluation, error analysis, and a Streamlit prototype. The original dataset was preserved. After cleaning, the derived dataset contains 756 images and 3,168 annotated faces. A frozen split contains 529 training images, 114 validation images, and 113 test images.

Two training conditions were compared on the same split with seed 42. The baseline used the original images. The second condition used CLAHE on the luminance channel. The baseline was selected because its validation mAP@0.5:0.95 was 63.74%, compared with 63.22% for CLAHE. On the held-out test set, the selected model achieved precision 90.34%, recall 88.66%, F1 89.49%, mAP@0.5 92.34%, and mAP@0.5:0.95 62.39%. The application prototype supports image, video, and webcam input.

**Keywords:** face mask detection, YOLO26s, object detection, CLAHE, validation, error analysis, Streamlit

## 1. Introduction

Face mask detection combines object localization and class prediction. For every relevant face, the model must predict a bounding box and assign a mask-status class. This is more demanding than image classification because several faces can appear in one image and the model must handle different scales, poses, lighting conditions, and partial occlusion.

The project objective is to build a reproducible two-class detector and evaluate it without using the test set for model selection. The main research question for the improvement experiment is whether applying CLAHE to the luminance channel improves detection compared with the original-image baseline.

The work is organized into three notebooks. Notebook 01 audits and prepares the data. Notebook 02 trains the baseline and CLAHE variants and selects a checkpoint using validation data. Notebook 03 evaluates the frozen model on the test set and runs inference on independent demonstration media.

## 2. Dataset and data governance

### 2.1 Original data and annotation format

The source package was attached in Kaggle as `qgdong/maskfacedataset`. The inspected annotations use Pascal VOC XML files paired with image files. The annotation convention used for conversion is one-based inclusive VOC coordinates. The project records this convention explicitly because a one-pixel difference changes the normalized YOLO box.

The source provenance and license metadata were not fully verified during this project. This is reported as a limitation rather than inferred from the directory name or the Kaggle slug.

### 2.2 Approved cleaning decisions

The audit found a third label, `mask_weared_incorrect`. The project decision was to exclude every image containing that label because the final task has two target classes. Exclusion was performed at image level so that an image was never retained with an incomplete set of face annotations.

The audit also found right-boundary boxes with `xmax=401` for images whose width is 400 pixels. After reviewing the affected crops and contact sheet, the approved correction changed only the ten remaining boxes from 401 to 400. The original files under `data/raw/` were not overwritten.

### 2.3 Split and leakage control

The final derived set contains 756 images. The frozen group-aware split uses seed 42 and target ratios of 70/15/15. The split contains 529 train images, 114 validation images, and 113 test images. Exact byte hashes, pixel hashes, dHash candidates, reviewed pHash relations, and the available manual group information were checked before export. No known exact or reviewed related group crosses a split boundary.

Hash checks cannot prove that all subjects, videos, or acquisition sessions are independent because complete source/session metadata was unavailable. This limitation is carried into the interpretation of the test result.

![Figure 1. Frozen split sizes](figures/fig01_split_distribution.png)

*Figure 1. Image and annotation counts in the frozen split.*

### 2.4 Class mapping and distribution

The final class mapping is `with_mask=0` and `without_mask=1`. The training set contains 1,827 `with_mask` objects and 399 `without_mask` objects. Validation contains 375 and 82 objects, while test contains 406 and 79 objects respectively. The class imbalance is preserved in the split and is considered when interpreting per-class recall.

![Figure 2. Class distribution](figures/fig02_class_distribution.png)

*Figure 2. Annotated object counts by class and split.*

## 3. YOLO dataset preparation

The cleaned Pascal VOC annotations were converted to YOLO format. For an image width `W` and height `H`, a VOC box `(xmin, ymin, xmax, ymax)` was converted to the normalized YOLO representation

`x_center = ((xmin + xmax) / 2) / W`

`y_center = ((ymin + ymax) / 2) / H`

`box_width = (xmax - xmin) / W`

`box_height = (ymax - ymin) / H`

The export validated image-label pairing, class IDs, object counts, normalized coordinates, split coverage, and source preservation. The final Kaggle handoff status was `dataset_exported_and_validated`. The local YAML reference is `data/dataset/yolo26s_seed42_v1/data.yaml` when the ignored local artifact is available.

The preparation helpers are covered by 20 unit tests using synthetic images and XML files. The tests include invalid boxes, missing annotations, split leakage, group conflicts, output placement, normalization, and source preservation.

## 4. Experimental setup

### 4.1 Environment and fixed settings

Training and evaluation were performed on Kaggle. The selected NB02 run recorded a Tesla T4 GPU, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Ultralytics 8.4.40, and OpenCV 4.14.0. The random seed was 42. The input size was 640 pixels, batch size was 16, and the maximum training length was 100 epochs with early stopping patience 20.

Inference used confidence threshold 0.25 and IoU threshold 0.70. For metric matching, a prediction was matched to a same-class ground-truth box when IoU reached 0.50. The test set was not used for training, tuning, or model selection.

### 4.2 Baseline and CLAHE experiment

The baseline was trained on the original images. The improvement branch applied CLAHE to the luminance channel in Lab color space with an 8 by 8 tile grid and clip limit 2.0. The labels and image dimensions were unchanged. Both branches used the same split, seed, model family, input size, and training protocol.

The baseline stopped at epoch 82 after early stopping. Its best validation mAP@0.5:0.95 was 63.93%, with a final reevaluation value of 63.74%. CLAHE reached its highest recorded value at epoch 99 and finished at 63.22% in the comparable evaluation. The two branches were each trained once, so the comparison describes this controlled run and does not establish stability across multiple seeds.

## 5. Validation results and model selection

| Method | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.9385 | 0.9015 | 0.9196 | 0.9031 | 0.6374 |
| CLAHE | 0.9386 | 0.9037 | 0.9208 | 0.8852 | 0.6322 |

![Figure 3. Validation comparison](figures/fig03_validation_comparison.png)

*Figure 3. Validation metrics for the two training conditions.*

CLAHE increased the fixed-threshold recall slightly, from 0.9015 to 0.9037, and changed F1 from 0.9196 to 0.9208. Its mAP@0.5 decreased by about 1.79 percentage points and its mAP@0.5:0.95 decreased by about 0.52 percentage points. The selection rule prioritized validation mAP@0.5:0.95, so the baseline checkpoint was selected. This rule was defined before reading the held-out test result.

The selected baseline checkpoint is the `best.pt` file from the baseline branch. Its SHA-256 is `6e38a45a53f1cd86e01b6e9584930b7bd15f3b1b50aee69dde1a4a9ee735e5fb`. The same digest is checked by the Streamlit application before loading a model.

## 6. Held-out test evaluation

The frozen baseline was evaluated on 113 test images containing 485 annotated faces. The result is shown below.

| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| with_mask | 0.9158 | 0.8842 | 0.8997 | 0.9320 | 0.6499 |
| without_mask | 0.8452 | 0.8987 | 0.8712 | 0.9148 | 0.5979 |
| Overall | 0.9034 | 0.8866 | 0.8949 | 0.9234 | 0.6239 |

![Figure 4. Test performance by class](figures/fig04_test_by_class.png)

*Figure 4. Test metrics for the selected baseline by class.*

The overall test mAP@0.5 is higher than the validation value, while mAP@0.5:0.95 is lower. These values come from different data subsets and do not by themselves prove overfitting. The `without_mask` class has lower precision and F1 than `with_mask`, while its recall is slightly higher. The lower precision is consistent with more false positive class assignments under the fixed threshold.

## 7. Error analysis

At confidence 0.25 and matching IoU 0.50, the test analysis counted 55 false negatives and 46 false positives. The logged error categories include 29 background false positives, 11 duplicate predictions, 4 class errors, and 2 localization errors. An image can contribute to more than one category because several faces can appear in the same frame.

![Figure 5. Error summary](figures/fig05_error_summary.png)

*Figure 5. Main error counts recorded on the test set.*

The analysis also examined small faces and dark images. Small faces were defined using the project threshold of less than 1% of image area. The analysis found lower correctness for the small-face group than for the non-small group. Brightness grouping was defined relatively within the test set, so it should be interpreted as a diagnostic grouping rather than a universal illumination threshold.

The most important practical failure mode is missed or weakly localized small faces in crowded scenes. The examples selected in NB03 show that a single image can combine missed faces, background detections, duplicate boxes, and class confusion. These findings suggest that future improvements should investigate scale and crowding while keeping validation as the selection split.

## 8. Inference speed and external demonstrations

The test run recorded mean preprocessing time of 2.04 ms, model inference time of 18.90 ms, and postprocessing time of 0.37 ms per image. The mean total was 21.64 ms per image, corresponding to approximately 46.22 FPS on the Kaggle GPU.

![Figure 6. Inference time components](figures/fig06_speed.png)

*Figure 6. Mean inference time components from the final evaluation run.*

NB03 also ran the frozen model on five external images and one video. The video contained 1,719 frames and produced an annotated MP4. These media demonstrate the application flow and are not part of the accuracy protocol. The Streamlit prototype exposes the same baseline checkpoint for image, video, and webcam input.

## 9. Reproducibility and implementation handoff

The repository contains the three source notebooks, preparation helpers, approved cleaning configuration, split decisions, Kaggle runner, tests, and Streamlit source. The notebook source files intentionally have empty outputs so they can be executed from a clean kernel. The corresponding completed Kaggle runs contain the actual outputs and logs.

The main run references are:

- [NB01 data preparation](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2)
- [NB02 training and experiments](https://www.kaggle.com/code/qgdong/cs406-mask-training)
- [NB03 final evaluation and inference](https://www.kaggle.com/code/qgdong/cs406-mask-evaluation)

The local checkpoint and generated dataset are excluded from Git because they are large binary artifacts. A clean clone therefore requires attaching the relevant Kaggle outputs or restoring the local artifacts before running the application or notebooks.

## 10. Limitations and future work

The source dataset license and complete acquisition metadata remain unresolved. Known hash and near-duplicate checks reduce obvious leakage risk but cannot establish independence of all people and sessions. The baseline and CLAHE comparison uses one seed per condition, so confidence intervals and multi-seed stability are unavailable. The test set was evaluated only after model selection, but the test result should still be interpreted with the known metadata limitation.

Future work should prioritize repeated-seed validation, more complete source grouping, calibration of the confidence threshold on validation, and targeted analysis of small faces and crowded scenes. Any new experiment should preserve the frozen test set and select configurations using validation data.

## References

1. Ultralytics. YOLO26 documentation. https://docs.ultralytics.com/models/yolo26/
2. Ultralytics. Train mode documentation. https://docs.ultralytics.com/modes/train/
3. Ultralytics. Validation mode documentation. https://docs.ultralytics.com/modes/val/
4. OpenCV. CLAHE documentation. https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html
5. Kaggle. CS406 Mask Preparation V2. https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2
6. Kaggle. CS406 Mask Training. https://www.kaggle.com/code/qgdong/cs406-mask-training
7. Kaggle. CS406 Mask Evaluation. https://www.kaggle.com/code/qgdong/cs406-mask-evaluation
