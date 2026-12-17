from uuid import UUID
from datetime import datetime

import psutil

from psycopg.types.json import Jsonb

from database.connection import get_connection


# ==================================================
# METRICAS DE RECURSOS
# ==================================================

def collect_resource_metrics():

    process = psutil.Process()

    memory = process.memory_info()

    cpu_times = process.cpu_times()

    return {
        "process_memory_rss_mb": (
            memory.rss / (1024 ** 2)
        ),

        "process_memory_vms_mb": (
            memory.vms / (1024 ** 2)
        ),

        "system_memory_percent": (
            psutil.virtual_memory().percent
        ),

        "process_cpu_user_seconds": (
            cpu_times.user
        ),

        "process_cpu_system_seconds": (
            cpu_times.system
        ),

        "process_threads": (
            process.num_threads()
        )
    }


# ==================================================
# REGISTRO INTERNO DE SOLICITUDES
# ==================================================

def insert_request(
    cursor,
    request_id,
    received_at,
    institution,
    traffic_timestamp,
    input_data,
    status_code,
    processing_time_ms,
    resource_metrics,
    error_message=None
):

    cursor.execute("""
        INSERT INTO inference_requests (
            request_id,
            received_at,
            institution,
            traffic_timestamp,
            input_data,
            status_code,
            processing_time_ms,
            resource_metrics,
            error_message
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s
        )
    """, (
        UUID(str(request_id)),
        received_at,
        institution,
        traffic_timestamp,
        Jsonb(input_data)
            if input_data is not None
            else None,
        status_code,
        processing_time_ms,
        Jsonb(resource_metrics),
        error_message
    ))


# ==================================================
# REGISTRO DE INFERENCIAS EXITOSAS
# ==================================================

def save_prediction(
    request_id,
    received_at,
    data,
    result,
    processing_time_ms
):

    resource_metrics = collect_resource_metrics()

    input_data = data.model_dump(mode="json")

    processed_at = result["processed_at"]

    if isinstance(processed_at, str):

        processed_at = datetime.fromisoformat(
            processed_at
        )

    with get_connection() as connection:

        with connection.cursor() as cursor:

            # Registrar la solicitud

            insert_request(
                cursor=cursor,
                request_id=request_id,
                received_at=received_at,
                institution=data.institution,
                traffic_timestamp=data.timestamp,
                input_data=input_data,
                status_code=200,
                processing_time_ms=processing_time_ms,
                resource_metrics=resource_metrics
            )

            # Registrar la prediccion

            cursor.execute("""
                INSERT INTO predictions (
                    request_id,
                    model_version,
                    institution,
                    traffic_timestamp,
                    n_bytes,
                    n_packets,
                    n_flows,
                    is_anomaly,
                    anomaly_score,
                    threshold,
                    normalized_values,
                    inference_time_ms,
                    processed_at
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s
                )
            """, (
                UUID(str(request_id)),
                result["model_version"],
                data.institution,
                data.timestamp,
                data.n_bytes,
                data.n_packets,
                data.n_flows,
                result["is_anomaly"],
                result["anomaly_score"],
                result["threshold"],
                Jsonb(result["normalized_values"]),
                result["processing_time_ms"],
                processed_at
            ))

    return True


# ==================================================
# REGISTRO DE SOLICITUDES FALLIDAS
# ==================================================

def save_failed_request(
    request_id,
    received_at,
    status_code,
    processing_time_ms,
    error_message,
    institution=None,
    traffic_timestamp=None,
    input_data=None
):

    resource_metrics = collect_resource_metrics()

    with get_connection() as connection:

        with connection.cursor() as cursor:

            insert_request(
                cursor=cursor,
                request_id=request_id,
                received_at=received_at,
                institution=institution,
                traffic_timestamp=traffic_timestamp,
                input_data=input_data,
                status_code=status_code,
                processing_time_ms=processing_time_ms,
                resource_metrics=resource_metrics,
                error_message=error_message
            )

    return True


# ==================================================
# CONSULTA DE ESTADISTICAS HISTORICAS
# ==================================================

def get_inference_summary():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT

                    (
                        SELECT COUNT(*)
                        FROM inference_requests
                    ) AS total_requests,

                    (
                        SELECT COUNT(*)
                        FROM inference_requests
                        WHERE status_code = 200
                    ) AS successful_requests,

                    (
                        SELECT COUNT(*)
                        FROM inference_requests
                        WHERE status_code >= 400
                    ) AS failed_requests,

                    (
                        SELECT COUNT(*)
                        FROM predictions
                    ) AS total_predictions,

                    (
                        SELECT COUNT(*)
                        FROM predictions
                        WHERE is_anomaly = FALSE
                    ) AS normal_predictions,

                    (
                        SELECT COUNT(*)
                        FROM predictions
                        WHERE is_anomaly = TRUE
                    ) AS anomalous_predictions,

                    (
                        SELECT AVG(inference_time_ms)
                        FROM predictions
                    ) AS average_inference_time_ms
            """)

            return cursor.fetchone()