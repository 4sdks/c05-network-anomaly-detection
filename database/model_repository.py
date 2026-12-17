import json

from contextlib import nullcontext

from pathlib import Path

from psycopg.types.json import Jsonb

from database.connection import get_connection


BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = BASE_DIR / "artifacts"


def register_model(
    version,
    status,
    artifact_uri=None,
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

    if status not in (
        "candidate",
        "active",
        "archived",
        "rejected"
    ):

        raise ValueError(
            "Estado del modelo invalido."
        )

    if artifact_uri is None:

        artifact_uri = f"artifacts/{version}"

    connection_context = (
        get_connection()
        if connection is None
        else nullcontext(connection)
    )

    with connection_context as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                INSERT INTO models (
                    model_version,
                    model_name,
                    algorithm,
                    status,
                    threshold,
                    metadata,
                    artifact_uri
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s
                )
                ON CONFLICT (model_version)
                DO NOTHING
            """, (
                version,
                metadata["model_name"],
                metadata["algorithm"],
                status,
                metadata["classification"]["threshold"],
                Jsonb(metadata),
                artifact_uri
            ))

            inserted = cursor.rowcount == 1

    if verbose:

        if inserted:

            print(
                f"Modelo {version} registrado "
                f"correctamente. Estado: {status}"
            )

        else:

            print(
                f"Modelo {version} ya registrado. "
                "No se realizaron modificaciones."
            )

    return inserted


def list_models():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    model_version,
                    model_name,
                    algorithm,
                    status,
                    threshold,
                    artifact_uri,
                    created_at
                FROM models
                ORDER BY created_at, model_version
            """)

            return cursor.fetchall()