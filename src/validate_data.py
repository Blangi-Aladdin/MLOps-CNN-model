from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
# DVC experiment: comment added without changing validation behavior.

EXPECTED_SPLITS = {"train": 1034, "validation": 133, "test": 128}
EXPECTED_CLASSES = {"angular_leaf_spot", "bean_rust", "healthy"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def validate_dataset(raw_root: Path) -> dict:
    """Validate the raw dataset and return a deterministic quality report.

    Required Core checks:
      1. required splits exist;
      2. exactly the expected classes exist in every split;
      3. expected image counts are present;
      4. every image can be fully decoded by Pillow (`Image.load()` or equivalent);
      5. no split or class is empty.

    """
    # Initialise le rapport de qualité
    report = {
        "status": "PASS",
        "classes": sorted(EXPECTED_CLASSES),
        "total_images": 0,
        "splits": {}
    }

    # Parcourt les 3 ensembles : train, validation et test
    for split in EXPECTED_SPLITS:

        # Construit le chemin du dossier (exemple : data/raw/train)
        split_path = raw_root / split

        # 1. Vérifie que le dossier existe
        if not split_path.is_dir():
            # Dossier manquant
            raise RuntimeError(f"Missing dataset split: {split}")

        # 2. Récupère les noms des sous-dossiers (classes)
        classes = {
            p.name for p in split_path.iterdir() if p.is_dir()
        }

        # Vérifie que les classes correspondent à celles attendues
        if classes != EXPECTED_CLASSES:
            # Classes incorrectes
            raise RuntimeError(f"Invalid classes in {split}: {classes}")

        # Initialise le compteur d'images de cet ensemble
        total_images = 0

        # Stocke le nombre d'images pour chaque classe
        class_counts = {}

        # Parcourt les 3 classes dans un ordre fixe
        for classe in sorted(EXPECTED_CLASSES):

            # Construit le chemin de la classe
            # Exemple : data/raw/train/healthy
            class_path = split_path / classe

            # 3. Récupère uniquement les fichiers images
            images = [
                p for p in class_path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]

            # Ajoute le nombre d'images au compteur
            total_images += len(images)

            # Enregistre le nombre d'images de cette classe
            class_counts[classe] = len(images)

            # 4. Vérifie que la classe n'est pas vide
            if not images:
                # Classe vide
                raise RuntimeError(f"Empty class: {split}/{classe}")

            # 5. Parcourt les images pour vérifier leur lisibilité
            for image_path in sorted(images):
                try:
                    # Ouvre l'image avec Pillow
                    with Image.open(image_path) as img:

                        # Force le décodage complet de l'image
                        img.load()

                # Signale une image corrompue en conservant l'erreur d'origine
                except Exception as e:
                    raise OSError(
                        f"Corrupted image: {image_path}"
                    ) from e

        # Vérifie le nombre total d'images dans cet ensemble
        # Exemple : train doit contenir exactement 1034 images
        if total_images != EXPECTED_SPLITS[split]:
            # Nombre d'images incorrect
            raise RuntimeError(f"Invalid image count in {split}: {total_images}")
        # Ajoute les images de cet ensemble au total général
        report["total_images"] += total_images
        # Enregistre le nombre d'images de cet ensemble
        report["splits"][split] = {
            "total_images": total_images,
            "class_counts": class_counts
        }

    # Retourne le rapport de validation
    return report


def main() -> None:
    report = validate_dataset(Path("data/raw"))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_quality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
