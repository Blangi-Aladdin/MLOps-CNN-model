
# AI53 — Reproducible CNN Image Classification with MLOps

## 1. Project Overview

This project implements a reproducible Machine Learning workflow for classifying bean leaf images into three categories:

- **Angular Leaf Spot**
- **Bean Rust**
- **Healthy**

The objective is not only to train a Convolutional Neural Network (CNN), but also to establish a reliable MLOps workflow covering data validation, reproducibility, experiment tracking, model selection, and final evaluation.

The project was developed as part of the **AI53 — MLOps course at UTBM**.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Machine Learning development |
| PyTorch | CNN training and inference |
| uv | Python environment and dependency management |
| DVC | Data versioning and pipeline execution |
| MLflow | Experiment tracking and model logging |
| Git / GitHub | Source code versioning |
| pytest | Automated testing |

Development environment: Ubuntu on WSL2, Python 3.12, CPU-based training.

## 3. Dataset

The project uses the Beans image classification dataset.

| Dataset Split | Images |
|---|---:|
| Training | 1,034 |
| Validation | 133 |
| Test | 128 |
| **Total** | **1,295** |

Images are resized to **96 × 96 pixels** during preprocessing.

Data quality validation checks dataset structure, class distribution, image integrity, and expected image counts.

See [DATASET_SOURCE.md](DATASET_SOURCE.md) for dataset information and licensing.

## 4. MLOps Pipeline

The implemented DVC pipeline contains three stages:

```text
Raw Dataset
     |
     v
[ validate ]
     |
     v
[ prepare ]
     |
     +--------> CNN Training (PyTorch)
     |                |
     |                v
     |              MLflow
     |                |
     |                v
     |          Selected Model
     |                |
     v                v
[        evaluate       ]
             |
             v
     Test Metrics
     Confusion Matrix
```

**DVC stages:**

- `validate`: verifies raw dataset quality.
- `prepare`: preprocesses images and generates dataset manifests.
- `evaluate`: evaluates a selected MLflow model on the test dataset.

CNN training is executed separately using `src/train.py` and tracked through MLflow.

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/Blangi-Aladdin/MLOps-CNN-model.git
cd MLOps-CNN-model
```

Install the Python dependencies:

```bash
uv sync --locked
```

The project uses Python 3.12 and a CPU-compatible PyTorch environment.

Follow [docs/SETUP.md](docs/SETUP.md) for detailed installation instructions.

Dataset archives must be provided locally and prepared according to the lab instructions.

## 6. Running the Workflow

### Step 1 — Validate and prepare data

Once the raw dataset is available in `data/raw`:

```bash
uv run --locked dvc repro prepare
```

This runs the necessary validation and preprocessing stages.

### Step 2 — Start MLflow

Open a dedicated terminal:

```bash
uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1
```

MLflow UI:

http://127.0.0.1:5000

Keep the MLflow server running during training and evaluation.

### Step 3 — Train the CNN

In another terminal:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python -m src.train
```

Training parameters are configured in `params.yaml`.

Each experiment records its hyperparameters, training and validation metrics, environment information, Git provenance, and trained model in MLflow.

### Step 4 — Select a model

Choose the desired finished MLflow Run using validation metrics.

Update `params.yaml`:

```yaml
selection:
  run_id: "YOUR_MLFLOW_RUN_ID"
```

### Step 5 — Run final evaluation

```bash
uv run --locked dvc repro
```

DVC executes the stages that require updating, including the final test evaluation.

The evaluation generates:

- `reports/test_metrics.json`
- `reports/test_confusion_matrix.png`

## 7. Experiment Tracking and Model Selection

The project compares CNN configurations with and without data augmentation.

Training uses controlled random seeds to support repeatability.

The implementation also includes **model checkpointing**:

- Validation Macro F1 is monitored after each epoch.
- The model weights achieving the highest validation Macro F1 are retained.
- The best model is saved locally and logged to MLflow.

Each run includes a provenance manifest identifying its training configuration, Git commit, dataset identity, software environment, and MLflow Run ID.

## 8. Experimental Results

The following results were obtained using a CNN trained for four epochs.

### Validation comparison

| Configuration | Final Validation Accuracy | Final Validation Macro F1 |
|---|---:|---:|
| Without augmentation | 61.65% | 0.6048 |
| With augmentation | 58.65% | 0.5665 |

Although the final-epoch metrics were lower with augmentation, this experiment achieved its best validation Macro F1 of **0.6336 at epoch 3**.

The checkpointing mechanism preserves this better-performing model.

### Final test evaluation

The selected checkpoint was evaluated on 128 held-out test images.

| Metric | Result |
|---|---:|
| Test Accuracy | **64.06%** |
| Test Macro F1 | **0.6198** |

The confusion matrix revealed that Bean Rust recognition remains a significant limitation of the current CNN.

These results represent an experimental baseline rather than a production-ready disease detection system.

## 9. Reproducibility and Testing

Reproducibility is supported through:

- Fixed random seeds for Python, NumPy, and PyTorch.
- Seeded DataLoader generators and workers.
- Locked Python dependencies with `uv.lock`.
- Git commit tracking and clean-working-tree verification.
- Dataset identity tracking.
- DVC stage dependencies and output checks.
- MLflow experiment provenance.

Run the automated test suite:

```bash
uv run --locked pytest -q
```

**Latest verified result: 19 tests passed.**

Identical training metrics were also observed across repeated executions using the same configuration in the tested environment.

## 10. Repository Structure

```text
.
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── reports/
├── src/
│   ├── data.py
│   ├── evaluate.py
│   ├── model.py
│   ├── prepare.py
│   ├── provenance.py
│   ├── reproducibility.py
│   ├── train.py
│   └── validate_data.py
├── tests/
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── pyproject.toml
├── uv.lock
└── LAB_REPORT.md
```

Generated datasets, model files, and experimental outputs may be stored locally or managed through DVC and MLflow rather than directly committed to Git.

## 11. Project Status and Limitations

The main Phase 1 MLOps components have been implemented and tested, including data validation, reproducibility, experiment tracking, model checkpointing, and final evaluation.

Current limitations include:

- Moderate overall classification performance.
- Low recall for the Bean Rust class.
- CPU-only training in the tested environment.
- Dependence on a running MLflow server and accessible experiment artifacts for final evaluation.
- No configured DVC remote storage demonstrated in the current workflow.

Future improvements may include additional controlled experiments, enhanced CNN architectures, and improved class-specific performance.

## 12. Course Documentation

The original lab documentation remains available:

- [Setup Instructions](docs/SETUP.md)
- [Lab Hints](docs/HINTS.md)
- [MLflow API Reference](docs/MLFLOW_API_REFERENCE.md)
- [Dataset Source and License](DATASET_SOURCE.md)
- [Starter Audit Report](LAB_REPORT.md)

The implementation follows the educational objectives of AI53 MLOps Phase 1.
