from datetime import datetime, timezone
from uuid import uuid4

from psycopg.errors import ForeignKeyViolation

from app.schemas import PredictionRequest
from app.inference import InferenceEngine

from database.connection import get_connection

from database.inference_repository import (
    save_prediction,
    get_inference_summary
)


def main():

    print("=" * 60)
    print("PRUEBA DE ROLLBACK TRANSACCIONAL")
    print("=" * 60)

    before = get_inference_summary()

    print("\nEstado inicial:")

    print("Solicitudes:", before["total_requests"])
    print("Predicciones:", before["total_predictions"])

    engine = InferenceEngine()

    data = PredictionRequest(
        institution=0,
        timestamp="2023-10-09T00:00:00Z",
        n_bytes=22650855016,
        n_packets=24425836,
        n_flows=493287
    )

    result = engine.predict(
        institution=data.institution,
        timestamp=data.timestamp,
        n_bytes=data.n_bytes,
        n_packets=data.n_packets,
        n_flows=data.n_flows
    )

    request_id = str(uuid4())

    # Provocar una violacion de clave foranea

    result["model_version"] = "version-inexistente"

    print("\nSolicitud de prueba:", request_id)

    print("Version utilizada:", result["model_version"])

    error_detected = False

    try:

        save_prediction(
            request_id=request_id,
            received_at=datetime.now(timezone.utc),
            data=data,
            result=result,
            processing_time_ms=result["processing_time_ms"]
        )

    except ForeignKeyViolation:

        error_detected = True

        print("\nError de clave foranea detectado: OK")

        print("Rollback ejecutado")

    # Verificar ausencia de registros parciales

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT COUNT(*) AS total
                FROM inference_requests
                WHERE request_id = %s
            """, (request_id,))

            request_count = cursor.fetchone()["total"]

            cursor.execute("""
                SELECT COUNT(*) AS total
                FROM predictions
                WHERE request_id = %s
            """, (request_id,))

            prediction_count = cursor.fetchone()["total"]

    after = get_inference_summary()

    print("\nVerificacion de registros parciales:")

    print("Solicitud de prueba:", request_count)
    print("Prediccion de prueba:", prediction_count)

    print("\nEstado final:")

    print("Solicitudes:", after["total_requests"])
    print("Predicciones:", after["total_predictions"])

    assert error_detected, "No se produjo el error esperado"

    assert request_count == 0

    assert prediction_count == 0

    assert (
        before["total_requests"]
        == after["total_requests"]
    )

    assert (
        before["total_predictions"]
        == after["total_predictions"]
    )

    print("\nRESULTADO: PRUEBA SUPERADA")

    print("Integridad transaccional verificada")

    print("=" * 60)


if __name__ == "__main__":

    main()