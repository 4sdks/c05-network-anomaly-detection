from database.connection import get_connection

from database.model_repository import register_model

from database.training_repository import register_training


def register_training_cycle(
    version,
    status,
    artifact_uri=None
):

    if status not in ("candidate", "rejected"):

        raise ValueError(
            "Un nuevo entrenamiento debe registrarse "
            "como candidato o rechazado."
        )

    print("\n" + "=" * 65)
    print("REGISTRO TRANSACCIONAL EN POSTGRESQL")
    print("=" * 65)

    print(f"Version: {version}")
    print(f"Estado: {status}")

    with get_connection() as connection:

        model_inserted = register_model(
            version=version,
            status=status,
            artifact_uri=artifact_uri,
            connection=connection,
            verbose=False
        )

        if not model_inserted:

            raise ValueError(
                f"El modelo {version} ya esta registrado."
            )

        training_inserted = register_training(
            version=version,
            connection=connection,
            verbose=False
        )

        if not training_inserted:

            raise ValueError(
                "El entrenamiento ya esta registrado."
            )

    # La transaccion fue confirmada correctamente

    print("\nModelo registrado: OK")
    print("Entrenamiento registrado: OK")
    print("Transaccion confirmada: COMMIT")
    print("Promocion automatica: NO")

    print("=" * 65)

    return {
        "model_version": version,
        "status": status,
        "model_registered": model_inserted,
        "training_registered": training_inserted,
        "transaction_committed": True
    }