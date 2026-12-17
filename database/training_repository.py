import json

from contextlib import nullcontext

from pathlib import Path
from uuid import UUID

from psycopg.types.json import Jsonb

from database.connection import get_connection


BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = BASE_DIR / "artifacts"


def register_training(
    version,
    connection=None,
    verbose=True
):

    metadata_path = (
        ARTIFACTS_DIR
        / version
        / "metadata.json"
    )

    if not metadata_path.is_file():

        raise FileNotFoundError(
            f"Metadatos inexistentes: {metadata_path}"
        )

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata["model_version"] != version:

        raise ValueError(
            "Version inconsistente en los metadatos."
        )

    required_fields = [
        "training_run_id",
        "training",
        "validation_metrics",
        "test_metrics",
        "comparison"
    ]

    missing_fields = [
        field
        for field in required_fields
        if field not in metadata
    ]

    if missing_fields:

        raise ValueError(
            "Metadatos de entrenamiento incompletos: "
            + ", ".join(missing_fields)
        )

    training_run_id = UUID(
        metadata["training_run_id"]
    )

    training = metadata["training"]

    comparison = metadata["comparison"]

    reference_version = comparison[
        "reference_version"
    ]

    if comparison["candidate_version"] != version:

        raise ValueError(
            "Version candidata inconsistente."
        )

    connection_context = (
        get_connection()
        if connection is None
        else nullcontext(connection)
    )

    with connection_context as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                INSERT INTO training_runs (
                    training_run_id,
                    model_version,
                    reference_version,
                    started_at,
                    finished_at,
                    training_time_seconds,
                    training_metrics,
                    validation_metrics,
                    test_metrics,
                    comparison
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s
                )
                ON CONFLICT (training_run_id)
                DO NOTHING
            """, (
                training_run_id,
                version,
                reference_version,
                training["started_at"],
                training["finished_at"],
                training["fit_time_seconds"],
                Jsonb(training),
                Jsonb(metadata["validation_metrics"]),
                Jsonb(metadata["test_metrics"]),
                Jsonb(comparison)
            ))

            inserted = cursor.rowcount == 1

    if verbose:

        if inserted:

            print(
                "\nEntrenamiento registrado correctamente."
            )

            print(f"Training run ID: {training_run_id}")

            print(f"Version: {version}")

            print(
                f"Version de referencia: "
                f"{reference_version}"
            )

            print(
                f"Tiempo de entrenamiento: "
                f"{training['fit_time_seconds']:.4f} segundos"
            )

            print(
                f"F1 prueba: "
                f"{metadata['test_metrics']['f1']:.4f}"
            )

            print(
                f"Resultado de comparacion: "
                f"{comparison['status']}"
            )

        else:

            print(
                f"Entrenamiento {training_run_id} "
                "ya registrado. "
                "No se realizaron modificaciones."
            )

    return inserted


def list_training_runs():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    training_run_id,
                    model_version,
                    reference_version,
                    started_at,
                    finished_at,
                    training_time_seconds,
                    test_metrics->>'f1' AS f1_test,
                    comparison->>'status'
                        AS comparison_status
                FROM training_runs
                ORDER BY started_at DESC
            """)

            return cursor.fetchall()