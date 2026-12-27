# Face mask detection with YOLO26s

This project detects faces and classifies each one as `with_mask` or `without_mask`. It includes a reproducible data preparation workflow, a controlled comparison of two preprocessing methods and a Streamlit prototype for images, video and webcam input.

**Test result** — The selected model reached **62.39% mAP50-95** and **92.34% mAP50** on 113 held-out images containing 485 annotated faces.

[Full report in Vietnamese](reports/final_report.md) · [Streamlit instructions](app/README.md) · [Data preparation tests](tests/test_data_preparation.py)

## Results

The validation criterion was mAP50-95. Contrast enhancement with CLAHE improved F1 slightly at a fixed confidence threshold, but the original images produced higher mAP50-95. I selected the baseline before evaluating the held-out test set.

| Split | Method | Images | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | Original | 114 | 93.85% | 90.15% | 91.96% | 90.31% | 63.74% |
| Validation | CLAHE | 114 | 93.86% | 90.37% | 92.08% | 88.52% | 63.22% |
| Test | Selected baseline | 113 | 90.34% | 88.66% | 89.49% | 92.34% | 62.39% |

![Performance by class on the test split](reports/figures/fig04_test_by_class.png)

At confidence 0.25 and matching IoU 0.50, the model missed 55 faces and produced 46 false positives. These included 29 background detections, 11 duplicate boxes, 4 class errors and 2 localization errors. Small faces in crowded scenes were a recurring failure case.

## Dataset and experiment design

- The cleaned dataset contains 756 images with 3,168 labeled faces. The grouped split uses 529 training, 114 validation and 113 test images.
- I excluded 97 images containing the out-of-scope class `mask_weared_incorrect` and corrected 10 reviewed box boundaries in derived annotations. Original files stayed unchanged.
- Preparation checks cover exact duplicates, pixel matches and reviewed near-duplicate groups across the split. Missing source metadata prevents a guarantee of subject-level independence.
- Training used Ultralytics 8.4.40, PyTorch, a Tesla T4, 640-pixel inputs and seed 42. Each condition was run once. More seeds are needed to check the stability of the 0.52 percentage point validation gap.

## Run the data checks

Use Python 3.11 or later in an isolated environment from the repository root. These tests use generated images and XML fixtures. They do not require a training dataset or checkpoint.

```bash
python -m pip install numpy pandas Pillow PyYAML
python -m unittest discover -s tests -p test_data_preparation.py -v
```

## Run the prototype

Install a PyTorch build compatible with your environment and the dependencies in `requirements.txt`. The trained checkpoint is excluded from this repository. The [app guide](app/README.md) explains which baseline checkpoint is required and how its integrity is checked. Access to the Kaggle training output may be restricted.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py --server.address 127.0.0.1
```

Provide the selected `best.pt` through the app or at `models/trained/best.pt`. Counts in a video refer to frame-level detections. They can include the same person multiple times.

## Reproduce the experiment

1. [Prepare annotations and splits](notebooks/01_data_preparation_v2.ipynb) using the [reviewed decisions](configs/data_preparation_decisions.json).
2. [Train the baseline and CLAHE variant](notebooks/02_training_and_experiments.ipynb) and select on validation mAP50-95.
3. [Evaluate the frozen checkpoint](notebooks/03_final_evaluation_and_inference.ipynb) and inspect the [error analysis](reports/figures/fig05_error_summary.png).

The original data source and redistribution license remain unverified. The raw dataset, saved weights and Kaggle outputs are not bundled. The [report](reports/final_report.md) documents the environment, evaluation protocol, limitations and notebook runs.
