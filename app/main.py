import logging
import psycopg

from datetime import datetime, timezone

from fastapi.exceptions import RequestValidationError

from fastapi.exception_handlers import (
    request_validation_exception_handler
)

from starlette.concurrency import run_in_threadpool

from database.inference_repository import (
    save_prediction,
    save_failed_request
)

import time

from fastapi.responses import Response

from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST
)

from app.metrics import (
    HTTP_REQUESTS,
    HTTP_REQUEST_DURATION,
    MODEL_PREDICTIONS,
    MODEL_INFERENCE_DURATION,
    MODEL_ANOMALY_SCORE,
    MODEL_LOADED,
    MODEL_INFO
)

from uuid import uuid4

from app.schemas import (
    PredictionRequest,
    PredictionResponse
)

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException

from app.inference import InferenceEngine

logger = logging.getLogger(__name__)

from database.connection import check_connection


# ==================================================
# CICLO DE VIDA DE LA APLICACION
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Iniciando servicio de inferencia...")

    MODEL_LOADED.set(0)

    # Carga del motor de inferencia

    app.state.engine = InferenceEngine()

    engine = app.state.engine

    # Registro de disponibilidad del modelo

    MODEL_LOADED.set(1)

    # Informacion del modelo desplegado

    MODEL_INFO.info({

        "name": engine.metadata["model_name"],

        "version": engine.model_version,

        "algorithm": engine.metadata["algorithm"]
    })

    # Inicializacion de contadores de predicciones

    for classification in ("normal", "anomaly"):

        MODEL_PREDICTIONS.labels(
            model_version=engine.model_version,
            classification=classification
        ).inc(0)

    print("Motor de inferencia disponible")

    print(
        "Version del modelo:",
        engine.model_version
    )

    try:

        yield

    finally:

        # Finalizacion del servicio

        MODEL_LOADED.set(0)

        app.state.engine = None

        print("Servicio de inferencia finalizado")


# ==================================================
# CONFIGURACION DE FASTAPI
# ==================================================

app = FastAPI(

    title="Servicio de deteccion de anomalias",

    description=(
        "Servicio de inferencia para la deteccion "
        "de anomalias en el trafico de redes "
        "de telecomunicaciones mediante Isolation Forest."
    ),

    version="1.0.0",

    lifespan=lifespan
)


# ==================================================
# MIDDLEWARE DE METRICAS HTTP
# ==================================================

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):

    start_time = time.perf_counter()

    request.state.start_time = start_time

    request.state.received_at = datetime.now(
        timezone.utc
    )

    request.state.request_id = str(uuid4())

    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        return response

    finally:

        duration = (
            time.perf_counter() - start_time
        )

        route = request.scope.get("route")

        endpoint = getattr(
            route,
            "path",
            "unmatched"
        )

        # Excluir las consultas de Prometheus

        if request.url.path != "/metrics":

            HTTP_REQUESTS.labels(

                method=request.method,

                endpoint=endpoint,

                status=str(status_code)

            ).inc()

            HTTP_REQUEST_DURATION.labels(

                method=request.method,

                endpoint=endpoint

            ).observe(duration)
            
            
# ==================================================
# REGISTRO DE SOLICITUDES INVALIDAS
# ==================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    error: RequestValidationError
):

    if (
        request.method == "POST"
        and request.url.path == "/predict"
    ):

        processing_time_ms = (
            time.perf_counter()
            - request.state.start_time
        ) * 1000

        try:

            await run_in_threadpool(
                save_failed_request,
                request_id=request.state.request_id,
                received_at=request.state.received_at,
                status_code=422,
                processing_time_ms=processing_time_ms,
                error_message="Datos de entrada invalidos"
            )

        except Exception:

            logger.exception(
                "No se pudo registrar la solicitud invalida"
            )

    return await request_validation_exception_handler(
        request,
        error
    )


# ==================================================
# ENDPOINT HEALTHZ
# ==================================================

@app.get("/healthz", tags=["Estado del servicio"])
def healthz():

    return {
        "status": "ok"
    }


# ==================================================
# ENDPOINT READYZ
# ==================================================

@app.get(
    "/readyz",
    tags=["Estado del servicio"],
    responses={
        503: {
            "description": "Servicio no disponible"
        }
    }
)
def readyz(request: Request):

    engine = getattr(
        request.app.state,
        "engine",
        None
    )

    # Verificacion del motor de inferencia

    if engine is None or not engine.ready:

        raise HTTPException(
            status_code=503,
            detail="Motor de inferencia no disponible"
        )

    # Verificacion de PostgreSQL

    try:

        check_connection()

    except Exception as error:

        logger.exception(
            "PostgreSQL no disponible"
        )

        raise HTTPException(
            status_code=503,
            detail="Servicio de persistencia no disponible"
        ) from error

    return {

        "status": "ready",

        "model_version": engine.model_version,

        "institutions": len(engine.institutions),

        "profiles": len(engine.profiles),

        "database": "available"
    }


# ==================================================
# ENDPOINT PREDICT
# ==================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inferencia"],
    responses={
        500: {
            "description": "Error interno del servicio"
        },
        503: {
            "description": "Servicio no disponible"
        }
    }
)
def predict(
    data: PredictionRequest,
    request: Request
):

    request_id = request.state.request_id

    received_at = request.state.received_at

    start_time = request.state.start_time

    def elapsed_ms():

        return (
            time.perf_counter() - start_time
        ) * 1000

    def register_failure(status_code, message):

        try:

            save_failed_request(
                request_id=request_id,
                received_at=received_at,
                status_code=status_code,
                processing_time_ms=elapsed_ms(),
                error_message=message,
                institution=data.institution,
                traffic_timestamp=data.timestamp,
                input_data=data.model_dump(mode="json")
            )

        except Exception:

            logger.exception(
                "No se pudo registrar la solicitud fallida"
            )

    # Verificacion de disponibilidad del motor

    engine = getattr(
        request.app.state,
        "engine",
        None
    )

    if engine is None or not engine.ready:

        message = "Motor de inferencia no disponible"

        register_failure(503, message)

        raise HTTPException(
            status_code=503,
            detail=message
        )

    # Ejecucion de la inferencia

    try:

        result = engine.predict(
            institution=data.institution,
            timestamp=data.timestamp,
            n_bytes=data.n_bytes,
            n_packets=data.n_packets,
            n_flows=data.n_flows
        )

    except ValueError as error:

        register_failure(422, str(error))

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception(
            "Error durante la inferencia"
        )

        register_failure(
            500,
            "Error interno de inferencia"
        )

        raise HTTPException(
            status_code=500,
            detail="Error interno de inferencia"
        ) from error

    # Incorporacion del identificador

    result["request_id"] = request_id

    # Persistencia transaccional

    try:

        save_prediction(
            request_id=request_id,
            received_at=received_at,
            data=data,
            result=result,
            processing_time_ms=elapsed_ms()
        )

    except psycopg.OperationalError as error:

        logger.exception(
            "PostgreSQL no disponible"
        )

        raise HTTPException(
            status_code=503,
            detail="Servicio de persistencia no disponible"
        ) from error

    except Exception as error:

        logger.exception(
            "Error durante el almacenamiento de la prediccion"
        )

        raise HTTPException(
            status_code=500,
            detail="Error de persistencia"
        ) from error

    # Registro de la prediccion en Prometheus

    MODEL_PREDICTIONS.labels(
        model_version=engine.model_version,
        classification=result["classification"]
    ).inc()

    # Registro del tiempo de inferencia

    MODEL_INFERENCE_DURATION.labels(
        model_version=engine.model_version
    ).observe(
        result["processing_time_ms"] / 1000
    )

    # Registro del puntaje de anomalia

    MODEL_ANOMALY_SCORE.labels(
        model_version=engine.model_version
    ).observe(
        result["anomaly_score"]
    )

    # Devolucion del resultado

    return result


# ==================================================
# ENDPOINT MODEL INFO
# ==================================================

@app.get(
    "/model/info",
    tags=["Informacion del modelo"]
)
def model_info(request: Request):

    engine = getattr(
        request.app.state,
        "engine",
        None
    )

    if engine is None or not engine.ready:

        raise HTTPException(
            status_code=503,
            detail="Motor de inferencia no disponible"
        )

    return engine.metadata


# ==================================================
# ENDPOINT METRICS
# ==================================================

@app.get(
    "/metrics",
    tags=["Observabilidad"]
)
def metrics():

    return Response(

        content=generate_latest(),

        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )