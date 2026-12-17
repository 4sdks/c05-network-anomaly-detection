import json
import hashlib
import platform
import re
import shutil
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import numpy as np
import sklearn
import joblib

from training.config import (
    ARTIFACTS_DIR,
    DATASET_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    MODEL_NAME,
    FEATURES,
    TIMEZONE,
    TEMPORAL_RESOLUTION,
    HOURS_PER_WEEK,
    REFERENCE_CONTAMINATION
)


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):

            sha256.update(block)

    return sha256.hexdigest()


def file_information(path):

    return {
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path)
    }


def validate_version(version):

    if not re.fullmatch(
        r"v\d+\.\d+\.\d+", version
    ):

        raise ValueError(
            "Formato de version invalido. "
            "Utilizar vX.Y.Z."
        )

    destination = ARTIFACTS_DIR / version

    if destination.exists():

        raise FileExistsError(
            f"La version {version} ya existe. "
            "No se permite sobrescribirla."
        )

    return destination


def register_model(
    version,
    model,
    threshold,
    profiles,
    training_metrics,
    validation_metrics,
    test_metrics,
    comparison
):

    print("\n=== REGISTRO DE NUEVA VERSION ===")

    destination = validate_version(version)

    if model.feature_names_in_.tolist() != FEATURES:

        raise ValueError(
            "Variables predictoras incompatibles."
        )

    if not np.isfinite(threshold):

        raise ValueError(
            "Umbral de clasificacion invalido."
        )

    if comparison["candidate_version"] != version:

        raise ValueError(
            "Version candidata inconsistente."
        )

    institutions = int(
        profiles["institution"].nunique()
    )

    if len(profiles) != (
        institutions * HOURS_PER_WEEK
    ):

        raise ValueError(
            "Cantidad de perfiles inconsistente."
        )

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Identificador unico del entrenamiento
    training_run_id = str(uuid4())

    # Directorio temporal para evitar publicar
    # artefactos parcialmente generados
    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=".training_",
            dir=ARTIFACTS_DIR
        )
    )

    try:

        model_path = (
            temporary_dir / "model.joblib"
        )

        profiles_path = (
            temporary_dir / "profiles.csv"
        )

        metadata_path = (
            temporary_dir / "metadata.json"
        )

        # Almacenar modelo y perfiles
        joblib.dump(model, model_path)

        profiles.to_csv(
            profiles_path,
            index=False
        )

        # Estado de la version
        status = (
            "candidate"
            if comparison["accepted"]
            else "rejected"
        )

        # Generar metadatos
        metadata = {

            "model_name": MODEL_NAME,

            "model_version": version,

            "training_run_id": training_run_id,

            "status": status,

            "algorithm": type(model).__name__,

            "metadata_created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "learning_type": "unsupervised",

            "timezone": TIMEZONE,

            "temporal_resolution": (
                TEMPORAL_RESOLUTION
            ),

            "normalization": {
                "method": (
                    "institution_hour_of_week_median"
                ),
                "transformation": "Normal",
                "institutions": institutions,
                "profiles": len(profiles),
                "hours_per_week": HOURS_PER_WEEK
            },

            "features": (
                model.feature_names_in_.tolist()
            ),

            "hyperparameters": model.get_params(),

            "classification": {
                "score_method": "-score_samples",
                "threshold": float(threshold),
                "reference_contamination": (
                    REFERENCE_CONTAMINATION
                ),
                "anomaly_condition": (
                    "score > threshold"
                )
            },

            "training": training_metrics,

            "validation_metrics": (
                validation_metrics
            ),

            "test_metrics": test_metrics,

            "comparison": comparison,

            "datasets": {
                "original": file_information(
                    DATASET_PATH
                ),
                "validation": file_information(
                    VALIDATION_PATH
                ),
                "test": file_information(
                    TEST_PATH
                )
            },

            "dependencies": {
                "python": platform.python_version(),
                "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__
            },

            "artifacts": {
                "model": file_information(
                    model_path
                ),
                "profiles": file_information(
                    profiles_path
                )
            },

            "automatic_promotion": False
        }

        # Almacenar metadatos
        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        # Verificar integridad de los archivos
        for artifact in metadata["artifacts"].values():

            path = (
                temporary_dir
                / artifact["filename"]
            )

            if (
                calculate_sha256(path)
                != artifact["sha256"]
            ):

                raise ValueError(
                    f"Error de integridad: {path.name}"
                )

        # Verificar nuevamente que la version
        # no exista antes de publicar
        if destination.exists():

            raise FileExistsError(
                f"La version {version} ya existe."
            )

        # Publicar el directorio completo
        temporary_dir.rename(destination)

    except Exception:

        if temporary_dir.exists():

            shutil.rmtree(temporary_dir)

        raise

    # Mostrar resultados
    print(f"Modelo: {MODEL_NAME}")
    print(f"Version: {version}")
    print(f"Estado: {status}")

    print(
        f"Training run ID: {training_run_id}"
    )

    print(
        f"Instituciones: {institutions}"
    )

    print(
        f"Perfiles historicos: {len(profiles):,}"
    )

    print(f"Umbral: {threshold:.16f}")

    print("\n=== ARTEFACTOS GENERADOS ===")

    for artifact in metadata["artifacts"].values():

        print(
            f"\nArchivo: {artifact['filename']}"
        )

        print(
            f"Tamano: {artifact['size_bytes']:,} bytes"
        )

        print(
            f"SHA256: {artifact['sha256']}"
        )

    print("\nArchivo: metadata.json")

    print(
        "Tamano:",
        (destination / "metadata.json")
        .stat().st_size,
        "bytes"
    )

    print("\nVerificacion de integridad: OK")

    print("Promocion automatica: NO")

    print(f"Directorio: {destination}")

    print("\nVersion registrada correctamente.")

    return metadata