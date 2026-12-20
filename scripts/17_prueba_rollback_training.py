from unittest.mock import patch

from database.connection import get_connection

from database.training_service import (
    register_training_cycle
)


TEST_VERSION = "v999.999.999"


def get_counts():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    (SELECT COUNT(*) FROM models)
                        AS modelos,
                    (SELECT COUNT(*) FROM training_runs)
                        AS entrenamientos
            """)

            return cursor.fetchone()


def insert_test_model(
    version,
    status,
    artifact_uri=None,
    connection=None,
    verbose=False
):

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
                %s,
                'C05',
                'IsolationForest',
                %s,
                0.5499799204092015,
                '{}'::jsonb,
                'test/rollback'
            )
        """, (version, status))

    print("Insercion del modelo de prueba: OK")

    return True


def main():

    print("=" * 65)
    print("PRUEBA DE ROLLBACK DEL REGISTRO DE ENTRENAMIENTOS")
    print("=" * 65)

    before = get_counts()

    print("\nEstado inicial:")
    print("Modelos:", before["modelos"])
    print("Entrenamientos:", before["entrenamientos"])

    error_detected = False

    with (
        patch(
            "database.training_service.register_model",
            side_effect=insert_test_model
        ),

        patch(
            "database.training_service.register_training",
            side_effect=RuntimeError(
                "Fallo controlado del registro de entrenamiento"
            )
        )
    ):

        try:

            register_training_cycle(
                version=TEST_VERSION,
                status="candidate"
            )

        except RuntimeError as error:

            if str(error) != (
                "Fallo controlado del registro de entrenamiento"
            ):

                raise

            error_detected = True

            print("\nError controlado detectado: OK")
            print("Detalle:", error)

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT COUNT(*) AS total
                FROM models
                WHERE model_version = %s
            """, (TEST_VERSION,))

            partial_records = cursor.fetchone()["total"]

    after = get_counts()

    print("\nEstado final:")
    print("Modelos:", after["modelos"])
    print("Entrenamientos:", after["entrenamientos"])

    print("\nRegistros parciales:", partial_records)

    assert error_detected

    assert partial_records == 0

    assert before == after

    print("\nRESULTADO: PRUEBA SUPERADA")
    print("Rollback transaccional verificado")

    print("=" * 65)


if __name__ == "__main__":

    main()