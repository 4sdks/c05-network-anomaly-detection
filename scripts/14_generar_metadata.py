import json
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import sklearn
import joblib

# ==================================================
# CONFIGURACION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VERSION = "v1.0.0"
MODELO = "C05"
CONTAMINACION_REFERENCIA = 0.05

ARTIFACT_DIR = BASE_DIR / "artifacts" / VERSION

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
PROFILES_PATH = ARTIFACT_DIR / "profiles.csv"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"

OPTIMIZATION_PATH = (
    BASE_DIR / "resultados" / "optimizacion_modelo_c.csv"
)

# ==================================================
# CARGA DE ARTEFACTOS
# ==================================================

modelo = joblib.load(MODEL_PATH)

perfiles = pd.read_csv(PROFILES_PATH)

optimizacion = pd.read_csv(
    OPTIMIZATION_PATH,
    dtype={"umbral": str}
)

# ==================================================
# RECUPERACION DE LA CONFIGURACION SELECCIONADA
# ==================================================

seleccion = optimizacion[
    (optimizacion["transformacion"] == "Normal")
    & (
        optimizacion["contaminacion"]
        == CONTAMINACION_REFERENCIA
    )
]

if len(seleccion) != 1:
    raise ValueError(
        "No se encontro una configuracion unica para C05"
    )

configuracion = seleccion.iloc[0]

umbral = float(configuracion["umbral"])

# ==================================================
# VALIDACION DE LOS PERFILES HISTORICOS
# ==================================================

columnas_mediana = [
    "n_bytes_mediana",
    "n_packets_mediana",
    "n_flows_mediana"
]

if perfiles.isnull().any().any():
    raise ValueError("Existen valores nulos en los perfiles")

if perfiles.duplicated(
    subset=["institution", "hora_semana"]
).any():
    raise ValueError("Existen perfiles duplicados")

if not np.isfinite(
    perfiles[columnas_mediana].to_numpy()
).all():
    raise ValueError("Existen medianas no finitas")

if (perfiles[columnas_mediana] <= 0).any().any():
    raise ValueError("Existen medianas menores o iguales a cero")

if not perfiles["hora_semana"].between(0, 167).all():
    raise ValueError("Existen horas semanales invalidas")

cantidad_instituciones = int(
    perfiles["institution"].nunique()
)

if cantidad_instituciones != 30:
    raise ValueError("Cantidad de instituciones inesperada")

if not (
    perfiles.groupby("institution")["hora_semana"]
    .nunique()
    .eq(168)
    .all()
):
    raise ValueError("Existen perfiles semanales incompletos")

# ==================================================
# FUNCION DE VERIFICACION DE INTEGRIDAD
# ==================================================

def calcular_sha256(archivo):

    sha256 = hashlib.sha256()

    with open(archivo, "rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            sha256.update(bloque)

    return sha256.hexdigest()

# ==================================================
# GENERACION DE METADATOS
# ==================================================

metadata = {

    "model_name": MODELO,

    "model_version": VERSION,

    "algorithm": type(modelo).__name__,

    "metadata_created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "learning_type": "unsupervised",

    "timezone": "Europe/Prague",

    "temporal_resolution": "1_hour",

    "normalization": {
        "method": "institution_hour_of_week_median",
        "transformation": "Normal",
        "institutions": cantidad_instituciones,
        "profiles": len(perfiles),
        "hours_per_week": 168
    },

    "features": modelo.feature_names_in_.tolist(),

    "hyperparameters": modelo.get_params(),

    "classification": {
        "score_method": "-score_samples",
        "threshold": umbral,
        "reference_contamination": CONTAMINACION_REFERENCIA,
        "anomaly_condition": "score > threshold"
    },

    "training": {
        "observations": 141086,
        "fit_time_seconds": float(
            configuracion["tiempo_entrenamiento"]
        ),
        "device": "CPU"
    },

    "validation_metrics": {
        "precision": float(configuracion["precision"]),
        "recall": float(configuracion["recall"]),
        "f1": float(configuracion["f1"]),
        "fpr_aparente": float(
            configuracion["fpr_aparente"]
        ),
        "events_detected": int(
            configuracion["eventos_detectados"]
        ),
        "events_total": 120,
        "event_detection_rate": float(
            configuracion["tasa_eventos"]
        ),
        "evaluation_type": "synthetic_anomalies"
    },

    "dependencies": {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__
    },

    "artifacts": {
        "model": {
            "filename": MODEL_PATH.name,
            "size_bytes": MODEL_PATH.stat().st_size,
            "sha256": calcular_sha256(MODEL_PATH)
        },
        "profiles": {
            "filename": PROFILES_PATH.name,
            "size_bytes": PROFILES_PATH.stat().st_size,
            "sha256": calcular_sha256(PROFILES_PATH)
        }
    }
}

# ==================================================
# ALMACENAMIENTO DEL ARCHIVO JSON
# ==================================================

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        metadata,
        archivo,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    )

# ==================================================
# RESULTADOS
# ==================================================

print("=" * 65)
print("GENERACION DE ARTEFACTO VERSIONADO")
print("=" * 65)

print("Modelo:", MODELO)
print("Version:", VERSION)
print("Algoritmo:", type(modelo).__name__)

print("\nPERFILES HISTORICOS")
print("Instituciones:", cantidad_instituciones)
print("Cantidad de perfiles:", len(perfiles))
print("Validacion de perfiles: OK")

print("\nVARIABLES PREDICTORAS")

for variable in metadata["features"]:
    print("-", variable)

print("\nCONFIGURACION")
print("Contaminacion de referencia:", CONTAMINACION_REFERENCIA)
print("Umbral exacto:", umbral)

print("\nDEPENDENCIAS")

for nombre, version in metadata["dependencies"].items():
    print(nombre, ":", version)

print("\nARTEFACTOS")

for nombre, datos in metadata["artifacts"].items():
    print("\nArchivo:", datos["filename"])
    print("Tamano:", datos["size_bytes"], "bytes")
    print("SHA256:", datos["sha256"])

print("\nMETADATOS GENERADOS CORRECTAMENTE")
print("Archivo:", METADATA_PATH)

print("=" * 65)