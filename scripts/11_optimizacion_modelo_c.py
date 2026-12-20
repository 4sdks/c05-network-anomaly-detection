from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"
MODELOS = BASE_DIR / "modelos"

VARIABLES = ["n_bytes", "n_packets", "n_flows"]

CONTAMINACIONES = [
    0.01, 0.02, 0.05, 0.10, 0.15, 0.20
]

# Cargar datos originales
df = pd.read_csv(RESULTADOS / "dataset_poc.csv")

train = df[
    df["conjunto"] == "Entrenamiento"
].copy()

# Cargar validación con anomalías sintéticas
val = pd.read_csv(
    RESULTADOS / "dataset_sintetico.csv"
)

# Cargar perfiles temporales
perfiles = pd.read_csv(
    MODELOS / "perfiles_modelo_c.csv"
)

# Incorporar perfiles correspondientes
train = train.merge(
    perfiles,
    on=["institution", "hora_semana"],
    how="left",
    validate="many_to_one"
)

val = val.merge(
    perfiles,
    on=["institution", "hora_semana"],
    how="left",
    validate="many_to_one"
)

# Normalización temporal
VARIABLES_NORM = []

for variable in VARIABLES:

    columna = f"{variable}_norm_temporal"

    train[columna] = (
        train[variable]
        / train[f"{variable}_mediana"]
    )

    val[columna] = (
        val[variable]
        / val[f"{variable}_mediana"]
    )

    VARIABLES_NORM.append(columna)

# Verificar valores normalizados
for datos in [train, val]:

    valores = datos[VARIABLES_NORM].to_numpy()

    if not np.isfinite(valores).all():
        raise ValueError("Valores no finitos.")

    if (valores < 0).any():
        raise ValueError("Valores negativos.")

# Etiquetas sintéticas
y_real = val["anomalia_sintetica"]

resultados = []

# Evaluar ambas representaciones
for transformacion in ["Normal", "Log"]:

    X_train = train[VARIABLES_NORM].copy()
    X_val = val[VARIABLES_NORM].copy()

    # Transformación logarítmica
    if transformacion == "Log":

        X_train = np.log(
            X_train.clip(lower=1e-6)
        )

        X_val = np.log(
            X_val.clip(lower=1e-6)
        )

    # Configurar modelo
    modelo = IsolationForest(
        n_estimators=100,
        contamination="auto",
        max_samples=256,
        random_state=42,
        n_jobs=4
    )

    # Entrenar modelo
    inicio = perf_counter()

    modelo.fit(X_train)

    tiempo_entrenamiento = perf_counter() - inicio

    # Mayor puntuación = mayor anomalía
    score_train = -modelo.score_samples(X_train)
    score_val = -modelo.score_samples(X_val)

    print(f"\n=== TRANSFORMACION: {transformacion} ===")

    print(
        f"Tiempo de entrenamiento: "
        f"{tiempo_entrenamiento:.4f} segundos"
    )

    # Guardar modelo
    nombre_modelo = (
        f"modelo_c_{transformacion.lower()}.joblib"
    )

    joblib.dump(
        modelo,
        MODELOS / nombre_modelo
    )

    # Evaluar diferentes umbrales
    for contaminacion in CONTAMINACIONES:

        # Umbral calculado exclusivamente
        # con datos de entrenamiento
        umbral = np.quantile(
            score_train,
            1 - contaminacion
        )

        y_pred = (
            score_val > umbral
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_real,
            y_pred,
            labels=[0, 1]
        ).ravel()

        # Incorporar predicciones
        evaluacion = val.copy()
        evaluacion["prediccion"] = y_pred

        sinteticas = evaluacion[
            evaluacion["anomalia_sintetica"] == 1
        ]

        # Recall por tipo de anomalía
        recall_tipo = sinteticas.groupby(
            "tipo_anomalia"
        )["prediccion"].mean()

        # Detección por evento
        eventos = sinteticas.groupby(
            "id_evento"
        )["prediccion"].max()

        resultados.append({
            "transformacion": transformacion,
            "contaminacion": contaminacion,
            "umbral": umbral,
            "precision": precision_score(
                y_real, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_real, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_real, y_pred, zero_division=0
            ),
            "fpr_aparente": fp / (fp + tn),
            "recall_drop": recall_tipo.get("Drop", 0),
            "recall_spike": recall_tipo.get("Spike", 0),
            "recall_level_shift": recall_tipo.get(
                "Level_shift", 0
            ),
            "recall_ramp": recall_tipo.get("Ramp", 0),
            "eventos_detectados": int(eventos.sum()),
            "tasa_eventos": eventos.mean(),
            "tiempo_entrenamiento": tiempo_entrenamiento
        })

# Consolidar resultados
resultados_df = pd.DataFrame(resultados)

print("\n=== METRICAS GENERALES ===")

print(
    resultados_df[[
        "transformacion",
        "contaminacion",
        "precision",
        "recall",
        "f1",
        "fpr_aparente"
    ]].round(4).to_string(index=False)
)

print("\n=== RECALL POR TIPO DE ANOMALIA (%) ===")

tabla = resultados_df[[
    "transformacion",
    "contaminacion",
    "recall_drop",
    "recall_spike",
    "recall_level_shift",
    "recall_ramp"
]].copy()

columnas_recall = [
    "recall_drop",
    "recall_spike",
    "recall_level_shift",
    "recall_ramp"
]

tabla[columnas_recall] *= 100

print(tabla.round(2).to_string(index=False))

print("\n=== DETECCION POR EVENTO ===")

print(
    resultados_df[[
        "transformacion",
        "contaminacion",
        "eventos_detectados",
        "tasa_eventos"
    ]].round(4).to_string(index=False)
)

print("\n=== MEJORES CONFIGURACIONES SEGUN F1 ===")

print(
    resultados_df.sort_values(
        "f1", ascending=False
    )[[
        "transformacion",
        "contaminacion",
        "f1",
        "recall",
        "fpr_aparente",
        "recall_drop"
    ]].head(5).round(4).to_string(index=False)
)

# Guardar resultados
archivo = RESULTADOS / "optimizacion_modelo_c.csv"

resultados_df.to_csv(archivo, index=False)

print("\n=== ARCHIVOS GENERADOS ===")
print("modelo_c_normal.joblib")
print("modelo_c_log.joblib")
print(archivo.name)

print("\nOptimizacion finalizada correctamente.")