from pathlib import Path

import pandas as pd
import numpy as np
import joblib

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

# Cargar conjunto de prueba independiente
df = pd.read_csv(
    RESULTADOS / "dataset_sintetico_prueba.csv"
)

df["time"] = pd.to_datetime(df["time"], utc=True)

# Cargar modelo seleccionado
modelo = joblib.load(
    MODELOS / "modelo_c_normal.joblib"
)

# Cargar perfiles temporales
perfiles = pd.read_csv(
    MODELOS / "perfiles_modelo_c.csv"
)

# Recuperar configuración seleccionada en validación
optimizacion = pd.read_csv(
    RESULTADOS / "optimizacion_modelo_c.csv"
)

configuracion = optimizacion[
    (optimizacion["transformacion"] == "Normal")
    & np.isclose(optimizacion["contaminacion"], 0.05)
]

if len(configuracion) != 1:
    raise ValueError("Configuracion C05 no encontrada.")

umbral = float(configuracion["umbral"].iloc[0])

# ==========================================
# MODELO C05
# ==========================================

datos = df.merge(
    perfiles,
    on=["institution", "hora_semana"],
    how="left",
    validate="many_to_one"
)

variables_norm = []

for variable in VARIABLES:

    columna = f"{variable}_norm_temporal"

    datos[columna] = (
        datos[variable]
        / datos[f"{variable}_mediana"]
    )

    variables_norm.append(columna)

X = datos[variables_norm]

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Valores normalizados no validos.")

# Aplicar el modelo y el umbral seleccionado
score = -modelo.score_samples(X)

df["score_c05"] = score

df["C05"] = (
    score > umbral
).astype(int)

# ==========================================
# BASELINE ESTADISTICA
# ==========================================

baseline = pd.read_csv(
    RESULTADOS / "perfiles_baseline.csv"
)

datos_base = df.merge(
    baseline,
    on=["institution", "hora_semana"],
    how="left",
    validate="many_to_one"
)

if datos_base["observaciones"].isna().any():
    raise ValueError("Registros sin perfil estadistico.")

pred_base = pd.Series(False, index=datos_base.index)

for variable in VARIABLES:

    pred_base |= (
        (
            datos_base[variable]
            < datos_base[f"{variable}_limite_inferior"]
        )
        |
        (
            datos_base[variable]
            > datos_base[f"{variable}_limite_superior"]
        )
    )

df["Baseline"] = pred_base.astype(int).to_numpy()

# ==========================================
# METRICAS GENERALES
# ==========================================

METODOS = ["Baseline", "C05"]

y_real = df["anomalia_sintetica"]

metricas = []

for metodo in METODOS:

    y_pred = df[metodo]

    tn, fp, fn, tp = confusion_matrix(
        y_real,
        y_pred,
        labels=[0, 1]
    ).ravel()

    metricas.append({
        "metodo": metodo,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision_score(
            y_real, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_real, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_real, y_pred, zero_division=0
        ),
        "fpr_aparente": fp / (fp + tn)
    })

metricas_df = pd.DataFrame(metricas)

# ==========================================
# DETECCION POR TIPO Y GRUPO
# ==========================================

sinteticas = df[
    df["anomalia_sintetica"] == 1
].copy()

por_tipo = sinteticas.groupby(
    "tipo_anomalia"
)[METODOS].mean()

por_grupo = sinteticas.groupby(
    "grupo_trafico"
)[METODOS].mean()

# ==========================================
# DETECCION POR EVENTO Y DEMORA
# ==========================================

eventos = []

for id_evento, registros in sinteticas.groupby("id_evento"):

    registros = registros.sort_values("time")

    inicio = registros["time"].iloc[0]

    for metodo in METODOS:

        detecciones = registros[
            registros[metodo] == 1
        ]

        detectado = not detecciones.empty
        demora = None

        if detectado:

            demora = (
                detecciones["time"].iloc[0] - inicio
            ).total_seconds() / 3600

        eventos.append({
            "id_evento": id_evento,
            "metodo": metodo,
            "tipo": registros["tipo_anomalia"].iloc[0],
            "grupo": registros["grupo_trafico"].iloc[0],
            "detectado": int(detectado),
            "demora_horas": demora
        })

eventos_df = pd.DataFrame(eventos)

resumen_eventos = eventos_df.groupby("metodo").agg(
    eventos=("detectado", "size"),
    detectados=("detectado", "sum"),
    tasa_deteccion=("detectado", "mean"),
    demora_promedio=("demora_horas", "mean")
)

eventos_por_tipo = eventos_df.pivot_table(
    index="tipo",
    columns="metodo",
    values="detectado",
    aggfunc="mean"
)

# ==========================================
# COMPARACION VALIDACION VS PRUEBA
# ==========================================

c05_prueba = metricas_df[
    metricas_df["metodo"] == "C05"
].iloc[0]

c05_val = configuracion.iloc[0]

comparacion = pd.DataFrame([
    {
        "conjunto": "Validacion",
        "precision": c05_val["precision"],
        "recall": c05_val["recall"],
        "f1": c05_val["f1"],
        "fpr_aparente": c05_val["fpr_aparente"],
        "eventos_detectados": int(
            c05_val["eventos_detectados"]
        )
    },
    {
        "conjunto": "Prueba",
        "precision": c05_prueba["precision"],
        "recall": c05_prueba["recall"],
        "f1": c05_prueba["f1"],
        "fpr_aparente": c05_prueba["fpr_aparente"],
        "eventos_detectados": int(
            resumen_eventos.loc["C05", "detectados"]
        )
    }
])

# ==========================================
# MOSTRAR RESULTADOS
# ==========================================

print("=== EVALUACION FINAL INDEPENDIENTE ===")
print("Modelo seleccionado: C05")
print("Contaminacion de referencia: 0.05")
print(f"Umbral seleccionado: {umbral:.8f}")
print(f"Observaciones: {len(df)}")
print(f"Anomalias sinteticas: {y_real.sum()}")
print("Reentrenamiento: No")
print("Ajuste de umbral: No")

print("\n=== MATRICES DE CONFUSION ===")

print(
    metricas_df[
        ["metodo", "TP", "FP", "FN", "TN"]
    ].to_string(index=False)
)

print("\n=== METRICAS GENERALES ===")

print(
    metricas_df[[
        "metodo",
        "precision",
        "recall",
        "f1",
        "fpr_aparente"
    ]].round(4).to_string(index=False)
)

print("\n=== RECALL POR TIPO DE ANOMALIA (%) ===")
print((por_tipo * 100).round(2).to_string())

print("\n=== RECALL POR GRUPO DE TRAFICO (%) ===")
print((por_grupo * 100).round(2).to_string())

print("\n=== DETECCION POR EVENTO ===")
print(resumen_eventos.round(4).to_string())

print("\n=== EVENTOS DETECTADOS POR TIPO (%) ===")
print((eventos_por_tipo * 100).round(2).to_string())

print("\n=== MODELO C05: VALIDACION VS PRUEBA ===")
print(comparacion.round(4).to_string(index=False))

# ==========================================
# GUARDAR RESULTADOS
# ==========================================

archivos = {
    "evaluacion_final_metricas.csv": metricas_df,
    "evaluacion_final_por_tipo.csv": por_tipo.reset_index(),
    "evaluacion_final_por_grupo.csv": por_grupo.reset_index(),
    "evaluacion_final_eventos.csv": eventos_df,
    "evaluacion_final_resumen_eventos.csv":
        resumen_eventos.reset_index(),
    "evaluacion_final_predicciones.csv": df,
    "evaluacion_final_comparacion.csv": comparacion
}

print("\n=== ARCHIVOS GENERADOS ===")

for nombre, contenido in archivos.items():

    contenido.to_csv(
        RESULTADOS / nombre,
        index=False
    )

    print(nombre)

print("\nEvaluacion finalizada correctamente.")