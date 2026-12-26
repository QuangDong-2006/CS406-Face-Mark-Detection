# Face Mask Detection Using YOLO26

## Project Overview
This Computer Vision project will detect faces in images and classify each detected face into one of two face mask categories. The planned work includes dataset assessment, YOLO26s training, evaluation, error analysis, inference on new images, a Streamlit prototype, and a 5â€“10-page scientific report.

The dataset was audited and exported to YOLO on Kaggle. Source and license metadata remain **TBD**.

## Problem Statement
Given an image, locate relevant faces with bounding boxes and assign a target class to each detection. Assess localization and classification performance using a reproducible protocol that prevents data leakage.

## Target Classes
| Class | Meaning | Class ID |
| --- | --- | --- |
| `with_mask` | Face with a mask worn correctly | 0 |
| `without_mask` | Face without a mask | 1 |

Inspection found mask_weared_incorrect. The user approved excluding all 97 images containing it and correcting 10 reviewed right-boundary boxes in derived annotations. The original data stays unchanged.

## Proposed Model
The proposed main model is **YOLO26s**. The selected run used Ultralytics 8.4.40, Tesla T4, image size 640, seed 42 and the documented training configuration. The final checkpoint is recorded by SHA-256 in the report.

## Project Structure
The existing repository directory is the project root. No nested project directory is needed.

```text
CS406-Face-Mark-Detection/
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
|   |-- 01_data_preparation_v2.ipynb
|   |-- 02_training_and_experiments.ipynb
|   `-- 03_final_evaluation_and_inference.ipynb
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
**Notebook consolidation:** the nine original notebooks are reorganized into three:

| Notebook | Scope | Implementation status |
| --- | --- | --- |
| `01_data_preparation_v2.ipynb` | Inspection, cleaning, EDA, YOLO dataset preparation | Complete Kaggle preparation code; audit first, cleaning/EDA/export require reviewed decisions |
| `02_training_and_experiments.ipynb` | Baseline, validation, error analysis, experiments, model selection | Kaggle run ho?n t?t; baseline ???c ch?n b?ng validation |
| `03_final_evaluation_and_inference.ipynb` | Frozen-model test evaluation and inference on new images | Kaggle run ho?n t?t; test v? inference ?? ???c ?o |

Validation evaluation from the old notebook 06 belongs to notebook 02; final test evaluation belongs to notebook 03. Notebook 01 now contains the complete preparation workflow requested for Kaggle, including its reusable helper source so the `.ipynb` can be uploaded alone. Dataset statistics, annotation schema, class IDs and the frozen split are documented from Kaggle version 5. NB02 and NB03 also have completed private Kaggle runs with recorded metrics. Source/license metadata remains **TBD**.

## Running Notebook 01 on Kaggle

1. Import `notebooks/01_data_preparation_v2.ipynb` into Kaggle and attach `qgdong/maskfacedataset` through Add Input. Original source, license and dataset version remain **TBD**. CPU is enough; this notebook contains no installation, download or training commands.
2. Run sections 1â€“4 for the full audit. The notebook supports VOC-style XML after schema checks; it reports unsupported formats instead of guessing class IDs. If automatic path detection fails, set `DATASET_DIR` using the actual Input path.
3. Review `audit/summary.json`, label records, issues and duplicate candidates. Section 5 requires explicit class mapping, coordinate convention, approved cleaning choices and split policy. Unknown labels must be reported and their handling agreed before configuring exclusion. Excluding such data removes whole images, not only their unknown objects.
4. Choose verified existing splits, an explicit split manifest, or a newly approved group split. No ratios or new split are selected automatically. Manifest CSV columns are `image_path,split` for all audited images, including exclusions; an optional source-group CSV has `image_path,group_id`. Paths are relative to the attached dataset root.
5. Run sections 5â€“9 after reviewing the decisions. EDA and ground-truth previews use the confirmed **train** subset only. Unresolved decisions produce an `audit_only` handoff with blockers; they never produce a successful dataset status.
6. Successful export writes `dataset/images/{train,val,test}`, matching `dataset/labels/...`, `dataset/data.yaml`, manifests, cleaning logs and validation summaries under a fresh `results/data_preparation/<run_id>/` in the Kaggle working directory. Source files stay unchanged.
7. Save the Kaggle Notebook version with outputs, then attach that output in notebook 02 and locate `dataset/data.yaml` in the selected run. The YAML omits `path` and uses paths relative to its own directory. Keep the YAML and dataset together when relocating.

Hash and near-duplicate checks cannot prove independence of all subjects, videos or acquisition sessions. Review candidate groups and provide known source groups; the notebook records this limitation. Creating or replacing splits requires explicit approval and seed 42. Files are written exclusively: a changed preparation decision after export requires a fresh run rather than overwriting artifacts.

The canonical reusable functions live in `src/data/preparation.py`; the same source is embedded in notebook 01 for a single-file Kaggle upload. Helper changes must be synchronized with that embedded cell. NB02 and NB03 have completed Kaggle runs documented in `reports/report_draft.md`.

## Validation

`tests/test_data_preparation.py` checks the preparation helpers using synthetic images and XML in temporary directories. It does not execute notebooks or touch `data/raw/`:

```powershell
python -m unittest discover -s tests -p test_data_preparation.py -v
```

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

## Notebook 01 completed on Kaggle

Version 5 of qgdong/cs406-mask-data-preparation completed and exported a verified two-class YOLO dataset.
Local dataset YAML is data/dataset/yolo26s_seed42_v1/data.yaml. Train/validation/test have 529/114/113 images,
with 2226/457/485 annotated objects. Split is frozen at seed 42 with group-aware target ratios 70/15/15.
No detected exact, pixel or reviewed related group crosses splits. Source/session metadata remains incomplete,
so independence of all subjects/sources is not proven. IDs are with_mask=0 and without_mask=1.
VOC one-based inclusive coordinates are the documented interpretation. EDA used train only.
Decisions and the frozen manifests are embedded in notebook 01 and configs/data_preparation_decisions.json.
Reports and figures are under runs/kaggle/01_data_preparation/20261220T121938161864Z/.
The current result supersedes earlier staged-work instructions. NB02 and NB03 have completed Kaggle runs, with metrics recorded in the report draft.
