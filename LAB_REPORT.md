
# AI53 – MLOps Project Phase 1

## Milestone 0 – Starter Audit

### Objective

Audit the starter project to identify issues that prevent reproducible Machine Learning experiments.

The objective is to ensure that the CNN training workflow can be reproduced, validated, versioned and tracked using MLOps tools.

### Starter Audit – Identified Issues

| File / Setting | Problem | Proposed Fix |
|---|---|---|
| `src/reproducibility.py` | Random seeds are not fully configured for Python, NumPy, PyTorch and DataLoader workers. | Implement complete seed initialization to improve training repeatability. |
| `src/validate_data.py` | Dataset validation is not implemented. The function raises `NotImplementedError`. | Implement data-quality checks and generate a deterministic JSON report. |
| `src/provenance.py` | Experiment provenance is not fully implemented, preventing the recording of training conditions. | Implement provenance capture including Git, dataset identity, software environment, training settings and MLflow Run ID. |
| `src/train.py` | MLflow tracking is incomplete: parameters, metrics, dataset inputs, artifacts and the trained model are not fully logged. | Complete MLflow logging to ensure every training Run is traceable. |
| `src/data.py` / `src/reproducibility.py` | DataLoader shuffling does not use a generator correctly seeded with the configured random state. | Seed the generator using `make_generator()` to ensure repeatable data shuffling. |
| `dvc.yaml` | The DVC pipeline is not defined, preventing automatic dependency tracking and recomputation. | Create a four-stage DVC pipeline: `validate`, `prepare`, `train` and `evaluate`, with appropriate dependencies, parameters, metrics and outputs. |

### Engineering Checkpoint 1 – Reproducibility

**Question: Why is a working `model.pt` insufficient evidence that an experiment is reproducible?**

A working `model.pt` is not sufficient evidence of reproducibility because it contains the trained model weights but does not, by itself, describe the conditions under which the model was produced.

Reproducing the experiment requires:

- The original training code and Git commit.
- Dataset versions and identities.
- Hyperparameters and random seeds.
- Software dependencies and versions.
- The execution environment and training configuration.

Tools such as Git, DVC, uv and MLflow help record and manage these elements.

---

## Milestone 1 – Make Training Repeatable

### Environment Reproducibility

The project uses the following components:

| Component | Purpose |
|---|---|
| `pyproject.toml` | Defines project dependencies and Python requirements. |
| `uv.lock` | Records resolved dependency versions for reproducible installation. |
| `.venv/` | Contains the isolated Python environment used by the project. |

Dependencies are installed using:

```bash
uv sync --locked
```

### Random Seed Implementation

The reproducibility module initializes random number generators for Python, NumPy and PyTorch.

It also provides deterministic DataLoader shuffling and worker seed initialization.

### Verification Results

```text
tests/test_reproducibility.py

3 passed
```

### Engineering Checkpoint 2 – Random Seeds

**Question: Does `random_state=42` guarantee bit-for-bit identical results across every CPU, GPU and software environment?**

No. Setting `random_state=42` does not guarantee bit-for-bit identical results across different hardware and software environments.

A fixed seed controls pseudo-random number generation, but differences in hardware, library versions and non-deterministic operations may still produce different results.

---

## Milestone 2 – Dataset Versioning with DVC

### Dataset

The project uses the Beans image classification dataset.

| Dataset Split | Number of Images |
|---|---:|
| Training | 1,034 |
| Validation | 133 |
| Test | 128 |
| **Total** | **1,295** |

The dataset contains three classes:

- `angular_leaf_spot`
- `bean_rust`
- `healthy`

### DVC Tracking

The raw dataset is tracked using DVC through `data/raw.dvc`.

A local DVC remote named `lab-data` has been configured to store versioned data outside the Git repository.

### Verification Results

```text
1297 files pushed

Cache and remote 'lab-data' are in sync.
```

The number of transferred DVC objects does not directly represent the number of dataset images.

### Engineering Checkpoint 3 – Git and DVC Remotes

**What does the Git remote store?**

The Git remote stores source code, configuration files, documentation, Git history and DVC metadata.

**What does the DVC remote store?**

The DVC remote stores versioned datasets and other DVC-managed artifacts.

**Does `git push` transfer DVC-managed raw images?**

No. `git push` transfers Git-tracked files, whereas `dvc push` transfers DVC-managed data to the configured DVC storage.

---

## Milestone 3 – Data Quality Validation

### Objective

Validate the dataset before training to prevent corrupted or incorrectly structured data from entering the Machine Learning workflow.

### Implemented Checks

The data validation process verifies:

- Required dataset splits.
- Expected class names.
- Correct image counts.
- Image integrity.
- Non-empty classes.
- Deterministic reporting.

### Validation Report

The generated `reports/data_quality.json` confirms:

```json
{
  "status": "PASS",
  "total_images": 1295,
  "splits": {
    "train": {
      "total_images": 1034
    },
    "validation": {
      "total_images": 133
    },
    "test": {
      "total_images": 128
    }
  }
}
```

### Verification Results

```text
tests/test_data_validation.py
tests/test_validation_contract.py

7 passed
```

---

## Milestone 4 – DVC Pipeline Design

### Pipeline Architecture

The implemented DVC pipeline contains four stages:

```text
Raw Dataset
     |
     v
  VALIDATE
     |
     v
  PREPARE
   /    \
  v      v
TRAIN  EVALUATE
```

The `train` and `evaluate` stages form separate branches.

### Stage Responsibilities

| Stage | Responsibility |
|---|---|
| `validate` | Validate the raw dataset and produce the quality report. |
| `prepare` | Prepare the images and generate dataset manifests. |
| `train` | Train the CNN and record the experiment in MLflow. |
| `evaluate` | Evaluate a selected MLflow Run using the test dataset. |

The evaluation stage loads the selected MLflow model and does not depend directly on the training stage.

### Verification Results

The four stages were recognized using:

```bash
uv run --locked dvc stage list
```

The dependency graph was checked using:

```bash
uv run --locked dvc dag
```

The training stage was successfully executed through DVC.

The latest pipeline verification returned:

```text
Data and pipelines are up to date.
```

---

## Milestone 5 – Experiment Provenance and MLflow

### Objective

Track every training experiment, including its configuration, environment, metrics and resulting model.

### Recorded Information

The experiment provenance manifest contains:

- Git commit SHA and working-tree status.
- Training dataset identity.
- Python and library versions.
- CPU or CUDA execution device.
- Training hyperparameters.
- MLflow Run ID.

### MLflow Tracking

Each training Run records:

- Training configuration and hyperparameters.
- Training dataset information.
- Per-epoch training and validation metrics.
- Total training time.
- Training reports and artifacts.
- The trained PyTorch model.

The implementation additionally saves the model checkpoint with the highest validation Macro F1.

### Engineering Checkpoint 4 – Git, DVC and MLflow

**Git:** Records the version of the source code, configuration and project history.

**DVC:** Records dataset and pipeline dependencies, versions and generated outputs.

**MLflow:** Records experiment parameters, metrics, artifacts, provenance and trained models.

### Verification

The experiment provenance test passed:

```text
tests/test_provenance.py

1 passed
```

---

## Milestone 6 – DVC Re-execution Predictions

### Objective

Predict which DVC stages require recomputation when project inputs or parameters change.

For these predictions, all pipeline outputs are assumed to be up to date, and the selected MLflow Run ID remains unchanged.

### Prediction Table

| Change | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Change `train.learning_rate` | REUSED | REUSED | RERUN | REUSED |
| Change `data.image_size` | REUSED | RERUN | RERUN | NEEDS UPDATE |
| Edit `src/validate_data.py` (quality report unchanged) | RERUN | REUSED | REUSED | REUSED |
| Edit only `README.md` | REUSED | REUSED | REUSED | REUSED |

### Engineering Checkpoint 5 – Explanation of DVC Predictions

**Case 1 – Changing train.learning_rate**

- VALIDATE: REUSED because the raw dataset and validation code remain unchanged.
- PREPARE: REUSED because image preprocessing does not depend on the learning rate.
- TRAIN: RERUN because train.learning_rate is a tracked parameter of the training stage.
- EVALUATE: REUSED because selection.run_id and the evaluation inputs remain unchanged.
**Case 2 – Editing src/validate_data.py without changing the quality report**

- VALIDATE: RERUN because its source code has changed.
- PREPARE: REUSED because the generated data_quality.json remains identical.
- TRAIN: REUSED because the prepared dataset and training inputs remain unchanged.
- EVALUATE: REUSED because the selected model and test inputs remain unchanged.

### Explanation – Learning Rate Change

Changing `train.learning_rate` affects the training configuration.

- **VALIDATE:** Reused because the raw dataset and validation dependencies remain unchanged.
- **PREPARE:** Reused because image preprocessing does not depend on the learning rate.
- **TRAIN:** Rerun because the training stage depends on `train.learning_rate`.
- **EVALUATE:** Reused because the selected MLflow Run ID remains unchanged.

### Remaining Milestone 6 Work

The remaining prediction cases, actual DVC recomputation results and the controlled learning-rate experiment must still be documented.

---
### Practical DVC Re-execution Checks

**Check 1 – No changes**

Command: `uv run --locked dvc repro train`

| Stage | Observed Result |
|---|---|
| VALIDATE | REUSED |
| PREPARE | REUSED |
| TRAIN | REUSED |
| EVALUATE | NOT RUN |

All inputs were unchanged. DVC reused the existing outputs without retraining the CNN.
**Check 2 – Validation source code change**

Command: `uv run --locked dvc repro train`

| Stage | Observed Result |
|---|---|
| VALIDATE | RERUN |
| PREPARE | REUSED |
| TRAIN | REUSED |
| EVALUATE | NOT RUN |

A comment was added to `src/validate_data.py` without changing validation behavior. DVC reran the validation stage, but the quality report remained identical. Therefore, PREPARE and TRAIN were reused.

**Check 3 – Changing train.learning_rate**

Command: `uv run --locked dvc repro train`

| Stage | Observed Result |
|---|---|
| VALIDATE | REUSED |
| PREPARE | REUSED |
| TRAIN | RERUN |
| EVALUATE | NOT RUN |

Learning rate: 0.0003
Git commit: 26a6f34
MLflow Run ID: 870ba4b0b6434dbfa1e1519a6554043b

Last-epoch validation accuracy: 0.6165
Last-epoch validation Macro-F1: 0.6109

DVC reran only TRAIN because the learning rate changed.
## Milestone 7 – Controlled Experiment Comparison

### Experiments Performed

Two training configurations have already been compared:

| Configuration | Final Validation Accuracy | Final Validation Macro F1 |
|---|---:|---:|
| Without data augmentation | 61.65% | 0.6048 |
| With data augmentation | 58.65% | 0.5665 |

The augmentation-enabled model achieved its best validation Macro F1 of **0.6336 at epoch 3**.

A controlled Run B was completed with `learning_rate = 0.0003`.

### Controlled Experiments A/B/C

| Experiment | Learning Rate | Dropout | Augmentation | Final Validation Accuracy | Final Validation Macro F1 |
|---|---:|---:|---|---:|---:|
| A | 0.001 | 0.30 | Enabled | 61.65% | 0.5665 |
| B | 0.0003 | 0.30 | Enabled | 61.65% | 0.6109 |
| C | 0.001 | 0.40 | Enabled | 57.89% | 0.5664 |

Run B achieved a higher last-epoch validation Macro F1 than Run A.

**Run C – Increased dropout**

Learning rate: 0.001
Dropout: 0.40
Augmentation: enabled

MLflow Run ID: 70ce8c60a09e405c933731e16eb6329c

Last-epoch validation accuracy: 0.5789
Last-epoch validation Macro-F1: 0.5664

Run B achieved the highest last-epoch validation Macro-F1
among A, B and C.

### Model Selection Criteria

The primary selection metric is validation Macro-F1 because it
gives equal importance to all three classes.

Validation accuracy is used as a tie-breaker.

Based on last-epoch validation Macro-F1, Run B performs
better than Runs A and C.

### Best Checkpoint Comparison

| Experiment | Best Epoch | Best Validation Macro F1 |
|---|---:|---:|
| A | 3 | 0.6336 |
| B | 4 | 0.6109 |
| C | 3 | 0.6095 |

Run A achieved the highest best-checkpoint validation Macro F1.

Although Run B had the highest last-epoch Macro F1, Run A
is the preferred candidate when comparing the saved checkpoints. 

## Milestone 8 – Model Selection and Final Evaluation

### Final Model Selection and Test Evaluation

Selected experiment: Run A

MLflow Run ID: 06cc9cc93a4a44f3980e3c88c0dedd08

Best validation Macro-F1: 0.6336
Best epoch: 3

Final test accuracy: 0.640625
Final test Macro-F1: 0.619828

Run A was selected based on its highest best-checkpoint
validation Macro-F1 among the three controlled experiments.

The test dataset was used for final evaluation,
not for selecting the model.

### Selected Model

The selected MLflow Run ID is:

```text
06cc9cc93a4a44f3980e3c88c0dedd08
```

This Run used data augmentation and model checkpointing.

Its best validation Macro F1 was **0.6336**, achieved at epoch 3.

### Final Test Results

The selected model was evaluated on 128 held-out test images.

| Metric | Result |
|---|---:|
| Test Accuracy | **64.06%** |
| Test Macro F1 | **0.6198** |

The evaluation generated:

- `reports/test_metrics.json`
- `reports/test_confusion_matrix.png`

### Model Limitations

The model shows uneven performance across the three classes.

The Bean Rust class is particularly difficult to identify, with approximately 33% recall in the final test.

Consequently, the current CNN is an experimental baseline and is not suitable for deployment as a reliable disease detection system without additional improvements.

---

## Automated Testing

The complete test suite was executed using:

```bash
uv run --locked pytest -q
```

Latest verified result:

```text
19 passed
```

## Project Status

The main MLOps components have been implemented and verified:

- Git versioning and GitHub synchronization.
- Locked Python dependencies with uv.
- Dataset versioning through DVC.
- Data quality validation.
- Four-stage DVC pipeline.
- MLflow tracking and experiment provenance.
- Model checkpointing.
- Final test evaluation.

**Remaining work before final submission:** run the final automated tests,
verify DVC and Git status, synchronize the required files with
DVC remote storage and GitHub, and check the final report for consistency.
