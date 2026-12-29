from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import platform
import subprocess
from importlib.metadata import version

import torch


def training_data_identity(
    train_manifest: Path = Path("data/processed/manifests/train.csv"),
    validation_manifest: Path = Path("data/processed/manifests/validation.csv"),
) -> str:
    """Return a deterministic identity for the training + validation manifests.

    This helper is provided because the final evaluator uses the same identity
    to verify that the selected MLflow Run matches the current prepared data.
    Do not hard-code the value.
    """
    paths = (train_manifest, validation_manifest)
    if any(not path.exists() for path in paths):
        return "unavailable"

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_run_manifest(params: dict, device: str, mlflow_run_id: str) -> dict:
    """Build experiment provenance metadata.

    TODO: collect at least:
      - Git commit SHA and whether the working tree is dirty;
      - identity of the prepared training + validation manifests;
      - Python, PyTorch, torchvision, DVC and MLflow versions;
      - OS/platform and CUDA runtime (when available);
      - compute device; random seed; image size; training parameters;
      - MLflow Run ID.

    Hints: subprocess, platform, importlib.metadata, torch,
    training_data_identity().
    """
    
    # Récupère le commit Git, si un dépôt est disponible
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    except subprocess.CalledProcessError:
        git_sha = "unavailable"
    # Vérifie si des modifications ne sont pas enregistrées dans Git
    
    try:
        git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL
            ).strip()
        )
    except subprocess.CalledProcessError:
        git_dirty = None
    # Calcule l'identité des données d'entraînement et de validation
    data_identity = training_data_identity()
    # Récupère les versions des bibliothèques
    software_versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": version("torchvision"),
        "dvc": version("dvc"),
        "mlflow": version("mlflow"),
    }
    # Récupère les informations du système et de CUDA
    system_info = {
        "os": platform.platform(),
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": device,
    }
    # Récupère les paramètres de l'expérience
    training_info = {
        "random_seed": params["train"]["random_state"],
        "image_size": params["data"]["image_size"],
        "training_params": params["train"],
        "augmentation": params["augmentation"],
        "mlflow_run_id": mlflow_run_id,
    }
    # Regroupe les métadonnées de l'expérience
    manifest = {
        "data": {
            "training_data_identity": data_identity
        },
        "execution": {
            "mlflow_run_id": mlflow_run_id,
            "random_state": training_info["random_seed"],
            "device": device
        },
        "environment": {
            **software_versions,
            **system_info
        },
        "configuration": {
            "image_size": training_info["image_size"],
            "training_params": training_info["training_params"],
            "augmentation": training_info["augmentation"]
        },
        "git": {
            "commit_sha": git_sha,
            "dirty": git_dirty
        }
    }

    return manifest


def write_run_manifest(params: dict, device: str, mlflow_run_id: str, path: Path) -> dict:
    manifest = build_run_manifest(params, device, mlflow_run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
