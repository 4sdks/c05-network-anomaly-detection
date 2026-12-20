
from pathlib import Path
from unittest.mock import patch

from training.main import run_training
from training.config import ARTIFACTS_DIR

from database.connection import get_connection


TEST_VERSION = "v1.3.0"
REFERENCE_VERSION = "v1.0.0"


def verify_database():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    (SELECT COUNT(*)
                     FROM models
                     WHERE model_version = %s) AS modelos,

                    (SELECT COUNT(*)
                     FROM training_runs
                     WHERE model_version = %s) AS entrenamientos
            """, (TEST_VERSION, TEST_VERSION))

            return cursor.fetchone()


def main():

    print("=" * 65)
    print("PRUEBA DE RECUPERACION DE ENTRENAMIENTO")
    print("=" * 65)

    artifact_dir = ARTIFACTS_DIR / TEST_VERSION

    if artifact_dir.exists():

        raise RuntimeError(
            "La version de prueba ya existe."
        )

    before = verify_database()

    assert before["modelos"] == 0
    assert before["entrenamientos"] == 0

    error_detected = False

    with patch(
        "training.main.register_training_cycle",
        side_effect=RuntimeError(
            "Fallo controlado de persistencia"
        )
    ):

        try:

            run_training(
                version=TEST_VERSION,
                reference_version=REFERENCE_VERSION
            )

        except RuntimeError as error:

            if str(error) != "Fallo controlado de persistencia":

                raise

            error_detected = True

            print("\nFallo controlado detectado: OK")

    print("\n=== VERIFICACION DE ARTEFACTOS ===")

    for filename in (
        "model.joblib",
        "profiles.csv",
        "metadata.json"
    ):

        artifact_path = artifact_dir / filename

        assert artifact_path.is_file()

        print(f"{filename}: CONSERVADO")

    after = verify_database()

    print("\n=== VERIFICACION DE POSTGRESQL ===")

    print("Modelos registrados:", after["modelos"])
    print("Entrenamientos registrados:", after["entrenamientos"])

    assert error_detected
    assert after["modelos"] == 0
    assert after["entrenamientos"] == 0

    print("\nRESULTADO: PRUEBA SUPERADA")
    print("Artefactos conservados correctamente")
    print("Version pendiente de recuperacion:", TEST_VERSION)

    print("=" * 65)


if __name__ == "__main__":

    main()
