# AI53 – MLOps Project Phase 1

## Milestone 0 – Starter Audit

### Objective

Audit the starter project to identify issues that
prevent reproducible machine learning experiments.

The goal is to ensure that the CNN training process
can be reproduced, verified, and tracked.
### Starter Audit – Identified Issues

| File / Setting | Problem | Proposed Fix |
|---|---|---|
| src/reproducibility.py | Random seeds are not fully configured for NumPy, PyTorch and DataLoader workers. | Implement complete seed initialization to improve training repeatability. |

| src/validate_data.py | Dataset validation is not implemented. The function raises NotImplementedError. | Implement the required data-quality checks and generate a deterministic JSON report. |

| src/provenance.py | build_run_manifest() is not implemented, preventing experiment provenance from being recorded. | Implement provenance capture including Git, data identity, environment, training settings and MLflow Run ID. |

| src/train.py | MLflow tracking is incomplete: parameters, metrics, dataset inputs, artifacts and the final model are not fully logged. | Implement all MLflow logging TODOs to ensure each training Run is traceable. |

| src/data.py / src/reproducibility.py | Training DataLoader shuffling uses a generator that is not seeded with the configured random state. | Seed the generator in make_generator() to make data shuffling repeatable. |

| dvc.yaml | The DVC pipeline is not defined, so stage dependencies and automatic recomputation are not configured. | Create a DVC pipeline with validate, prepare and evaluate stages and their dependencies. CNN training is executed separately and tracked with MLflow. |

### Engineering Checkpoint 1 – Reproducibility

A working model.pt is not sufficient evidence of reproducibility
because it only provides the trained model, not the complete
conditions under which it was produced.

Reproducing the experiment requires the original training code,
dataset versions, hyperparameters, random seeds, and software
environment.

### Engineering Checkpoint 2 – Random Seeds

No, random_state=42 does not guarantee bit-for-bit identical
results across different CPUs, GPUs or software environments.

A fixed seed controls pseudo-random number generation, but
hardware differences, library versions and non-deterministic
operations may still produce different results.