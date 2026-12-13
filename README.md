# Face Mask Detection Using YOLO26

## Project Overview
This Computer Vision project will detect faces in images and classify each detected face into one of two face mask categories. The planned work includes dataset assessment, YOLO26s training, evaluation, error analysis, inference on new images, a Streamlit prototype, and a 5–10-page scientific report.

The dataset is already available. Its quality, annotation schema, label vocabulary, class IDs, and split structure have not been verified. Dataset source, license, and validated image count: **TBD**.

## Problem Statement
Given an image, locate relevant faces with bounding boxes and assign a target class to each detection. Assess localization and classification performance using a reproducible protocol that prevents data leakage.

## Target Classes
| Class | Meaning | Class ID |
| --- | --- | --- |
| `with_mask` | Face with a mask worn correctly | TBD |
| `without_mask` | Face without a mask | TBD |

The dataset's actual labels remain unverified. Handling of additional labels, including incorrectly worn masks if present: **TBD**, subject to inspection and user approval.

## Proposed Model
The proposed main model is **YOLO26s**. Framework compatibility, pretrained weight identifier, library versions, GPU/CUDA environment, input resolution, and hyperparameters: **TBD**. No model has been downloaded or trained.

## Project Structure
The existing `Face Mask Detection/` directory is the project root. No nested `Face-Mask-Detection/` directory is needed.

```text
Face Mask Detection/
|-- app/
|   `-- .gitkeep
|-- configs/
|   `-- .gitkeep
|-- data/
|   |-- dataset/
|   |   `-- .gitkeep
|   |-- external/
|   |   `-- .gitkeep
|   |-- processed/
|   |   `-- .gitkeep
|   `-- raw/
|       |-- annotations/
|       `-- images/
|-- models/
|   |-- pretrained/
|   |   `-- .gitkeep
|   `-- trained/
|       `-- .gitkeep
|-- notebooks/
|   |-- 01_dataset_inspection.ipynb
|   |-- 02_dataset_cleaning.ipynb
|   |-- 03_exploratory_data_analysis.ipynb
|   |-- 04_dataset_preparation.ipynb
|   |-- 05_yolo26s_baseline.ipynb
|   |-- 06_model_evaluation.ipynb
|   |-- 07_error_analysis.ipynb
|   |-- 08_model_improvement.ipynb
|   `-- 09_final_inference.ipynb
|-- reports/
|   |-- figures/
|   |   `-- .gitkeep
|   `-- references/
|       `-- .gitkeep
|-- results/
|   |-- eda/
|   |   `-- .gitkeep
|   |-- error_analysis/
|   |   `-- .gitkeep
|   |-- figures/
|   |   `-- .gitkeep
|   |-- metrics/
|   |   `-- .gitkeep
|   `-- predictions/
|       `-- .gitkeep
|-- runs/
|   `-- .gitkeep
|-- src/
|   |-- data/
|   |   `-- __init__.py
|   |-- evaluation/
|   |   `-- __init__.py
|   |-- models/
|   |   `-- __init__.py
|   |-- utils/
|   |   `-- __init__.py
|   `-- __init__.py
|-- tests/
|   `-- .gitkeep
|-- .gitignore
|-- AGENTS.md
|-- PROJECT_CONTEXT.md
|-- README.md
`-- requirements.txt
```

Empty leaf directories contain `.gitkeep` placeholders. Dataset files, weights, runs, generated predictions, and large binary result artifacts are ignored by Git. Notebooks, source, configuration, documentation, metrics tables, and report figures remain eligible for tracking.

## Project Pipeline
1. Inspect the available dataset and verify annotation semantics.
2. Define approved cleaning rules and create derived data without changing originals.
3. Explore approved data and document class and bounding-box characteristics.
4. Prepare YOLO annotations and approved splits with leakage checks.
5. Train the YOLO26s baseline when explicitly requested.
6. Evaluate with a documented protocol.
7. Analyze validation errors.
8. Perform approved improvement experiments and select using validation data.
9. Freeze the final model, evaluate the held-out test set, and infer on independent images.
10. Build the Streamlit prototype and write the scientific report.

This pipeline is a roadmap. Each subsequent task requires a user request. The test set must never guide tuning or model selection. Use `SEED = 42` for applicable random operations.

## Evaluation Metrics
Planned metrics are precision, recall, F1-score, mAP@0.5, mAP@0.5:0.95, per-class performance, and a confusion matrix. Confidence thresholds, IoU matching protocol, evaluation split details, and any inference latency measurement protocol: **TBD**. All measured results: **TBD**.

## Project Status
**TASK 01 — Project Initialization:** directory scaffolding, nine Markdown-only notebooks, and project management files are initialized. Dataset quality and annotation format remain unverified. No dataset cleaning, EDA, split preparation, training, evaluation, or inference has been performed. The prototype and report have not been implemented.

## Installation Instructions
These instructions are for a later, explicitly authorized environment setup. No installation was performed during TASK 01.

1. Open this project root in a terminal.
2. Determine a compatible Python, GPU, CUDA, PyTorch, and Ultralytics combination. Exact versions and compute environment: **TBD**.
3. Optionally create and activate a virtual environment on Windows PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Follow the appropriate official PyTorch installation instructions for the chosen compute environment, then install the declared dependencies when authorized:

   ```powershell
   python -m pip install -r requirements.txt
   ```

`requirements.txt` intentionally leaves versions unpinned until the environment is established. Choose the intended environment as the VS Code notebook kernel. Do not run notebooks, download weights, or start training as part of initialization.
