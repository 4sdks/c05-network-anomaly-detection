from pathlib import Path

# Directorios del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent

RESULTADOS_DIR = BASE_DIR / "resultados"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Archivos de entrada
DATASET_PATH = RESULTADOS_DIR / "dataset_poc.csv"

VALIDATION_PATH = (
    RESULTADOS_DIR / "dataset_sintetico.csv"
)

TEST_PATH = (
    RESULTADOS_DIR / "dataset_sintetico_prueba.csv"
)

# Modelo
MODEL_NAME = "C05"
ALGORITHM = "IsolationForest"

# Variables originales
VARIABLES = [
    "n_bytes",
    "n_packets",
    "n_flows"
]

# Variables normalizadas
FEATURES = [
    f"{variable}_norm_temporal"
    for variable in VARIABLES
]

# Configuracion temporal
TIMEZONE = "Europe/Prague"
TEMPORAL_RESOLUTION = "1_hour"
HOURS_PER_WEEK = 168

# Configuracion del modelo
MODEL_PARAMS = {
    "n_estimators": 100,
    "contamination": "auto",
    "max_samples": 256,
    "random_state": 42,
    "n_jobs": 4
}

# Umbral externo de clasificacion
REFERENCE_CONTAMINATION = 0.05

# Version de referencia
REFERENCE_VERSION = "v1.0.0"

# Criterios de comparacion entre versiones
METRIC_TOLERANCE = 1e-9

# Incremento maximo admisible de la demora
MAX_DELAY_INCREASE = 0.10

# Resultados experimentales de la version inicial
REFERENCE_METRICS_PATH = (
    RESULTADOS_DIR / "evaluacion_final_metricas.csv"
)

REFERENCE_EVENTS_PATH = (
    RESULTADOS_DIR / "evaluacion_final_resumen_eventos.csv"
)