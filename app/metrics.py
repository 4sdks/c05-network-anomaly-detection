
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Info
)


# ==================================================
# METRICAS HTTP
# ==================================================

HTTP_REQUESTS = Counter(

    "http_requests_total",

    "Cantidad total de solicitudes HTTP",

    ["method", "endpoint", "status"]
)


HTTP_REQUEST_DURATION = Histogram(

    "http_request_duration_seconds",

    "Duracion de las solicitudes HTTP",

    ["method", "endpoint"],

    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0
    )
)


# ==================================================
# METRICAS DEL MODELO
# ==================================================

MODEL_PREDICTIONS = Counter(

    "model_predictions_total",

    "Cantidad total de predicciones",

    ["model_version", "classification"]
)


MODEL_INFERENCE_DURATION = Histogram(

    "model_inference_duration_seconds",

    "Tiempo de procesamiento del motor de inferencia",

    ["model_version"],

    buckets=(
        0.001,
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0
    )
)


MODEL_ANOMALY_SCORE = Histogram(

    "model_anomaly_score",

    "Distribucion de los puntajes de anomalia",

    ["model_version"],

    buckets=(
        0.2,
        0.3,
        0.4,
        0.5,
        0.55,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0
    )
)


MODEL_LOADED = Gauge(

    "model_loaded",

    "Disponibilidad del modelo de inferencia"
)


MODEL_INFO = Info(

    "model",

    "Informacion del modelo desplegado"
)
