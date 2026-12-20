from pathlib import Path

import pandas as pd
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

# Cargar dataset con anomalías sintéticas
df = pd.read_csv(
    RESULTADOS / "dataset_sintetico.csv"
)

df["time"] = pd.to_datetime(df["time"], utc=True)

# Cargar perfiles estadísticos
baseline = pd.read_csv(
    RESULTADOS / "perfiles_baseline.csv"
)

# Cargar modelos entrenados
modelo_a = joblib.load(MODELOS / "modelo_a.joblib")
modelo_b = joblib.load(MODELOS / "modelo_b.joblib")
modelo_c = joblib.load(MODELOS / "modelo_c.joblib")

# Cargar perfiles de normalización
perfiles_b = pd.read_csv(
    MODELOS / "perfiles_modelo_b.csv"
)

perfiles_c = pd.read_csv(
    MODELOS / "perfiles_modelo_c.csv"
)

# ==========================================
# BASELINE ESTADISTICA
# ==========================================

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
# MODELO A - VALORES ORIGINALES
# ==========================================

df["Modelo_A"] = (
    modelo_a.predict(df[VARIABLES]) == -1
).astype(int)

# ==========================================
# MODELO B - NORMALIZACION POR INSTITUCION
# ==========================================

datos_b = df.merge(
    perfiles_b,
    on="institution",
    how="left",
    validate="many_to_one"
)

variables_b = []

for variable in VARIABLES:

    columna = f"{variable}_norm"

    datos_b[columna] = (
        datos_b[variable]
        / datos_b[f"{variable}_mediana"]
    )

    variables_b.append(columna)

df["Modelo_B"] = (
    modelo_b.predict(datos_b[variables_b]) == -1
).astype(int)

# ==========================================
# MODELO C - NORMALIZACION TEMPORAL
# ==========================================

datos_c = df.merge(
    perfiles_c,
    on=["institution", "hora_semana"],
    how="left",
    validate="many_to_one"
)

variables_c = []

for variable in VARIABLES:

    columna = f"{variable}_norm_temporal"

    datos_c[columna] = (
        datos_c[variable]
        / datos_c[f"{variable}_mediana"]
    )

    variables_c.append(columna)

df["Modelo_C"] = (
    modelo_c.predict(datos_c[variables_c]) == -1
).astype(int)

# ==========================================
# METRICAS GENERALES
# ==========================================

METODOS = [
    "Baseline",
    "Modelo_A",
    "Modelo_B",
    "Modelo_C"
]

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
# DETECCION POR TIPO DE ANOMALIA
# ==========================================

sinteticas = df[df["anomalia_sintetica"] == 1]

por_tipo = []

for tipo, datos in sinteticas.groupby("tipo_anomalia"):

    for metodo in METODOS:

        por_tipo.append({
            "tipo": tipo,
            "metodo": metodo,
            "observaciones": len(datos),
            "detectadas": datos[metodo].sum(),
            "recall": datos[metodo].mean()
        })

tipo_df = pd.DataFrame(por_tipo)

# ==========================================
# DETECCION POR GRUPO DE TRAFICO
# ==========================================

por_grupo = []

for grupo, datos in sinteticas.groupby("grupo_trafico"):

    for metodo in METODOS:

        por_grupo.append({
            "grupo": grupo,
            "metodo": metodo,
            "observaciones": len(datos),
            "detectadas": datos[metodo].sum(),
            "recall": datos[metodo].mean()
        })

grupo_df = pd.DataFrame(por_grupo)

# ==========================================
# DETECCION POR EVENTO Y DEMORA
# ==========================================

eventos = []

for id_evento, datos in sinteticas.groupby("id_evento"):

    datos = datos.sort_values("time")

    inicio_evento = datos["time"].iloc[0]

    for metodo in METODOS:

        detecciones = datos[datos[metodo] == 1]

        detectado = not detecciones.empty

        demora = None

        if detectado:

            primera = detecciones["time"].iloc[0]

            demora = (
                primera - inicio_evento
            ).total_seconds() / 3600

        eventos.append({
            "id_evento": id_evento,
            "tipo": datos["tipo_anomalia"].iloc[0],
            "grupo": datos["grupo_trafico"].iloc[0],
            "metodo": metodo,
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
# MOSTRAR RESULTADOS
# ==========================================

print("=== COMPARACION GENERAL DE METODOS ===")

print(f"Observaciones: {len(df)}")
print(f"Anomalias sinteticas: {y_real.sum()}")

print("\n=== MATRICES DE CONFUSION ===")

print(
    metricas_df[
        ["metodo", "TP", "FP", "FN", "TN"]
    ].to_string(index=False)
)

print("\n=== METRICAS GENERALES ===")

print(
    metricas_df[
        [
            "metodo",
            "precision",
            "recall",
            "f1",
            "fpr_aparente"
        ]
    ].round(4).to_string(index=False)
)

print("\n=== RECALL POR TIPO DE ANOMALIA (%) ===")

print(
    (
        tipo_df.pivot(
            index="tipo",
            columns="metodo",
            values="recall"
        ) * 100
    ).round(2).to_string()
)

print("\n=== RECALL POR GRUPO DE TRAFICO (%) ===")

print(
    (
        grupo_df.pivot(
            index="grupo",
            columns="metodo",
            values="recall"
        ) * 100
    ).round(2).to_string()
)

print("\n=== DETECCION POR EVENTO ===")

print(resumen_eventos.round(4).to_string())

print("\n=== EVENTOS DETECTADOS POR TIPO (%) ===")

print(
    (eventos_por_tipo * 100)
    .round(2).to_string()
)

# ==========================================
# GUARDAR RESULTADOS
# ==========================================

archivos = {
    "comparacion_metricas.csv": metricas_df,
    "comparacion_por_tipo.csv": tipo_df,
    "comparacion_por_grupo.csv": grupo_df,
    "comparacion_eventos.csv": eventos_df,
    "comparacion_resumen_eventos.csv":
        resumen_eventos.reset_index(),
    "comparacion_predicciones.csv": df
}

print("\n=== ARCHIVOS GENERADOS ===")

for nombre, datos in archivos.items():

    datos.to_csv(
        RESULTADOS / nombre,
        index=False
    )

    print(nombre)

print("\nComparacion finalizada correctamente.")