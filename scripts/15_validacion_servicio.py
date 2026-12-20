
import sys
import time
import math

from pathlib import Path

import pandas as pd


# ==================================================
# CONFIGURACION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from app.inference import InferenceEngine


ARCHIVO_DATASET = (
    BASE_DIR / "resultados" /
    "dataset_sintetico_prueba.csv"
)

ARCHIVO_REFERENCIA = (
    BASE_DIR / "resultados" /
    "evaluacion_final_predicciones.csv"
)

ARCHIVO_SALIDA = (
    BASE_DIR / "resultados" /
    "validacion_servicio.csv"
)

SEMILLA = 42

TOLERANCIA = 1e-9


# ==================================================
# CARGA DE LOS DATOS
# ==================================================

print("=" * 65)
print("VALIDACION DEL SERVICIO RESPECTO DE LA POC")
print("=" * 65)

dataset = pd.read_csv(ARCHIVO_DATASET)

referencia = pd.read_csv(ARCHIVO_REFERENCIA)

datos = dataset.merge(

    referencia[
        [
            "institution",
            "id_time",
            "score_c05",
            "C05"
        ]
    ],

    on=["institution", "id_time"],

    how="inner",

    validate="one_to_one"
)

assert len(datos) == len(dataset) == len(referencia)

print("Observaciones de referencia:", len(datos))


# ==================================================
# SELECCION DE LA MUESTRA
# ==================================================

cantidades = {

    "sin modificar": 100,
    "drop": 50,
    "spike": 30,
    "level shift": 60,
    "ramp": 60
}

datos["tipo_normalizado"] = (

    datos["tipo_anomalia"]
    .str.lower()
    .str.strip()
    .str.replace("_", " ", regex=False)
    .str.replace("-", " ", regex=False)
)

muestras = []

for tipo, cantidad in cantidades.items():

    grupo = datos[
        datos["tipo_normalizado"] == tipo
    ]

    if len(grupo) < cantidad:

        raise ValueError(
            f"Observaciones insuficientes para {tipo}: "
            f"{len(grupo)}"
        )

    muestras.append(

        grupo.sample(
            n=cantidad,
            random_state=SEMILLA
        )
    )

muestra = pd.concat(
    muestras,
    ignore_index=True
)

print("\nDistribucion de la muestra:")

print(
    muestra["tipo_normalizado"]
    .value_counts()
    .to_string()
)

print("\nTotal de observaciones:", len(muestra))

print(
    "Instituciones representadas:",
    muestra["institution"].nunique()
)


# ==================================================
# CARGA DEL MOTOR DE INFERENCIA
# ==================================================

engine = InferenceEngine()

print("\nModelo cargado:", engine.model_version)

print("Umbral:", engine.threshold)


# ==================================================
# VALIDACION DE LAS PREDICCIONES
# ==================================================

resultados = []

inicio = time.perf_counter()

for fila in muestra.itertuples(index=False):

    resultado = engine.predict(

        institution=int(fila.institution),

        timestamp=fila.time,

        n_bytes=int(fila.n_bytes),

        n_packets=int(fila.n_packets),

        n_flows=int(fila.n_flows)
    )

    score_poc = float(fila.score_c05)

    score_servicio = resultado["anomaly_score"]

    clase_poc = int(fila.C05)

    clase_servicio = int(resultado["is_anomaly"])

    diferencia = abs(
        score_poc - score_servicio
    )

    resultados.append({

        "institution": fila.institution,

        "id_time": fila.id_time,

        "timestamp": fila.time,

        "tipo_anomalia": fila.tipo_anomalia,

        "score_poc": score_poc,

        "score_servicio": score_servicio,

        "diferencia_score": diferencia,

        "coincidencia_score": math.isclose(
            score_poc,
            score_servicio,
            rel_tol=0,
            abs_tol=TOLERANCIA
        ),

        "clasificacion_poc": clase_poc,

        "clasificacion_servicio": clase_servicio,

        "coincidencia_clasificacion": (
            clase_poc == clase_servicio
        ),

        "processing_time_ms": (
            resultado["processing_time_ms"]
        )
    })

tiempo_total = time.perf_counter() - inicio

df = pd.DataFrame(resultados)


# ==================================================
# RESULTADOS GENERALES
# ==================================================

total = len(df)

coincidencias_clase = int(
    df["coincidencia_clasificacion"].sum()
)

coincidencias_score = int(
    df["coincidencia_score"].sum()
)

print("\n" + "=" * 65)
print("RESULTADOS DE LA VALIDACION")
print("=" * 65)

print("Observaciones evaluadas:", total)

print(
    "Clasificaciones coincidentes:",
    coincidencias_clase
)

print(
    "Clasificaciones diferentes:",
    total - coincidencias_clase
)

print(
    "Coincidencia de clasificaciones:",
    f"{coincidencias_clase / total * 100:.2f}%"
)

print(
    "Puntajes coincidentes:",
    coincidencias_score
)

print(
    "Coincidencia de puntajes:",
    f"{coincidencias_score / total * 100:.2f}%"
)

print(
    "Tolerancia absoluta:",
    TOLERANCIA
)

print(
    "Diferencia maxima de puntaje:",
    f"{df['diferencia_score'].max():.12e}"
)

print(
    "Diferencia promedio de puntaje:",
    f"{df['diferencia_score'].mean():.12e}"
)

print(
    "Tiempo total de validacion:",
    f"{tiempo_total:.4f} segundos"
)

print(
    "Tiempo promedio de inferencia:",
    f"{df['processing_time_ms'].mean():.4f} ms"
)


# ==================================================
# RESULTADOS POR TIPO DE ANOMALIA
# ==================================================

print("\nCoincidencias por tipo de observacion:")

resumen = df.groupby("tipo_anomalia").agg(

    observaciones=(
        "coincidencia_clasificacion",
        "size"
    ),

    clasificaciones_coincidentes=(
        "coincidencia_clasificacion",
        "sum"
    ),

    puntajes_coincidentes=(
        "coincidencia_score",
        "sum"
    )
)

print(resumen.to_string())


# ==================================================
# ALMACENAMIENTO DE RESULTADOS
# ==================================================

df.to_csv(
    ARCHIVO_SALIDA,
    index=False
)

print("\nArchivo generado:")

print(ARCHIVO_SALIDA)


# ==================================================
# CONCLUSION
# ==================================================

print("\n" + "=" * 65)

if (
    coincidencias_clase == total
    and coincidencias_score == total
):

    print("VALIDACION SATISFACTORIA")

else:

    print("SE DETECTARON DIFERENCIAS")

    sys.exit(1)

print("=" * 65)
