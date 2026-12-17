
import argparse
import json
import re
import sys

from uuid import UUID

from training.config import ARTIFACTS_DIR

from training.registry import calculate_sha256

from database.connection import get_connection

from database.training_service import (
    register_training_cycle
)


def recover_training(version):

    print("=" * 65)
    print("RECUPERACION DEL REGISTRO DE ENTRENAMIENTO")
    print("=" * 65)

    print(f"Version: {version}")

    # Validar formato de version

    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):

        raise ValueError("Formato de version invalido.")

    artifact_dir = ARTIFACTS_DIR / version

    metadata_path = artifact_dir / "metadata.json"

    if not metadata_path.is_file():

        raise FileNotFoundError(
            f"No existen metadatos para {version}."
        )

    # Cargar metadatos

    with metadata_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata["model_version"] != version:

        raise ValueError(
            "La version no coincide con los metadatos."
        )

    status = metadata["status"]

    if status not in ("candidate", "rejected"):

        raise ValueError(
            "Estado de entrenamiento no permitido."
        )

    training_run_id = UUID(
        metadata["training_run_id"]
    )

    print(f"Training run ID: {training_run_id}")
    print(f"Estado original: {status}")

    # Verificar integridad de artefactos

    print("\n=== VERIFICACION DE ARTEFACTOS ===")

    for artifact_name in ("model", "profiles"):

        information = metadata["artifacts"][artifact_name]

        artifact_path = (
            artifact_dir / information["filename"]
        )

        if not artifact_path.is_file():

            raise FileNotFoundError(
                f"Artefacto inexistente: {artifact_path}"
            )

        if (
            artifact_path.stat().st_size
            != information["size_bytes"]
        ):

            raise ValueError(
                f"Tamano incorrecto: {artifact_path.name}"
            )

        if (
            calculate_sha256(artifact_path)
            != information["sha256"]
        ):

            raise ValueError(
                f"SHA256 incorrecto: {artifact_path.name}"
            )

        print(f"{artifact_path.name}: OK")

    print("Integridad de artefactos: OK")

    # Verificar registros existentes

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT model_version, status, metadata
                FROM models
                WHERE model_version = %s
            """, (version,))

            existing_model = cursor.fetchone()

            cursor.execute("""
                SELECT
                    training_run_id,
                    model_version,
                    reference_version,
                    training_metrics,
                    validation_metrics,
                    test_metrics,
                    comparison
                FROM training_runs
                WHERE training_run_id = %s
                   OR model_version = %s
            """, (training_run_id, version))

            existing_runs = cursor.fetchall()

    # Verificar si el registro ya fue confirmado

    if existing_model is not None and len(existing_runs) == 1:

        existing_run = existing_runs[0]

        if (
            existing_model["metadata"] == metadata
            and existing_run["training_run_id"] == training_run_id
            and existing_run["model_version"] == version
            and existing_run["reference_version"]
                == metadata["comparison"]["reference_version"]
            and existing_run["training_metrics"]
                == metadata["training"]
            and existing_run["validation_metrics"]
                == metadata["validation_metrics"]
            and existing_run["test_metrics"]
                == metadata["test_metrics"]
            and existing_run["comparison"]
                == metadata["comparison"]
        ):

            print("\nModelo previamente registrado: SI")
            print("Entrenamiento previamente registrado: SI")
            print("Consistencia de registros: OK")
            print("No se realizaron modificaciones.")
            print("RESULTADO: REGISTRO YA COMPLETADO")

            return

    # Rechazar registros parciales o inconsistentes

    if existing_model is not None or existing_runs:

        raise RuntimeError(
            "Existen registros parciales o inconsistentes. "
            "Se requiere revision manual."
        )

    # Recuperar registro pendiente

    print("\nRegistro pendiente detectado.")

    register_training_cycle(
        version=version,
        status=status
    )

    print("\nRESULTADO: RECUPERACION EXITOSA")
    print("Nuevo entrenamiento ejecutado: NO")
    print("Promocion automatica: NO")

    print("=" * 65)


def main():

    parser = argparse.ArgumentParser(
        description="Recuperar un registro de entrenamiento."
    )

    parser.add_argument(
        "--version",
        required=True
    )

    args = parser.parse_args()

    try:

        recover_training(args.version)

        return 0

    except Exception as error:

        print(
            f"\nERROR: {error}",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
