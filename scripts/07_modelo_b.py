from pathlib import Path
from time import perf_counter

import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"
MODELOS = BASE_DIR / "modelos"

MODELOS.mkdir(exist_ok=True)

VARIABLES = ["n_bytes", "n_packets", "n_flows"]

# Cargar el dataset preparado
df = pd.read_csv(RESULTADOS / "dataset_poc.csv")

# Separar entrenamiento y validación
train = df[df["conjunto"] == "Entrenamiento"].copy()
val = df[df["conjunto"] == "Validacion"].copy()

# Calcular medianas exclusivamente sobre entrenamiento
perfiles = train.groupby("institution")[VARIABLES].median()

# Verificar que no existan medianas iguales a cero
if (perfiles <= 0).any().any():
    raise ValueError("Existen medianas no positivas.")

# Identificar las columnas de referencia
perfiles = perfiles.rename(
    columns={v: f"{v}_mediana" for v in VARIABLES}
).reset_index()

# Incorporar las medianas correspondientes
train = train.merge(
    perfiles,
    on="institution",
    how="left",
    validate="many_to_one"
)

val = val.merge(
    perfiles,
    on="institution",
    how="left",
    validate="many_to_one"
)

# Normalizar las variables
VARIABLES_NORM = []

for variable in VARIABLES:

    columna = f"{variable}_norm"

    train[columna] = (
        train[variable] / train[f"{variable}_mediana"]
    )

    val[columna] = (
        val[variable] / val[f"{variable}_mediana"]
    )

    VARIABLES_NORM.append(columna)

X_train = train[VARIABLES_NORM]
X_val = val[VARIABLES_NORM]

# Verificar datos normalizados
if X_train.isna().any().any() or X_val.isna().any().any():
    raise ValueError("Existen valores sin normalizar.")

# Configurar Isolation Forest
modelo = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    max_samples=256,
    random_state=42,
    n_jobs=4
)

# Entrenar y medir el tiempo de entrenamiento
inicio = perf_counter()

modelo.fit(X_train)

tiempo_entrenamiento = perf_counter() - inicio

# Evaluar entrenamiento
train["prediccion"] = modelo.predict(X_train)
train["anomalia"] = train["prediccion"] == -1

# Evaluar validación
inicio = perf_counter()

val["prediccion"] = modelo.predict(X_val)

tiempo_inferencia = perf_counter() - inicio

val["anomalia"] = val["prediccion"] == -1

# Obtener puntuación de anomalía
val["score_anomalia"] = -modelo.score_samples(X_val)

# Información general
print("=== MODELO B - ISOLATION FOREST ===")
print("Metodologia: normalizacion por institucion")
print(f"Variables: {VARIABLES_NORM}")
print(f"Perfiles de normalizacion: {len(perfiles)}")
print(f"Arboles: {modelo.n_estimators}")
print(f"Contaminacion: {modelo.contamination}")
print(f"Muestras por arbol: {modelo.max_samples_}")
print(f"Random state: {modelo.random_state}")

# Rendimiento
print("\n=== RENDIMIENTO ===")

print(
    f"Tiempo de entrenamiento: "
    f"{tiempo_entrenamiento:.4f} segundos"
)

print(
    f"Tiempo de inferencia por lote: "
    f"{tiempo_inferencia:.4f} segundos"
)

print(
    f"Tiempo promedio por observacion: "
    f"{tiempo_inferencia / len(val) * 1000:.4f} ms"
)

# Resultados de entrenamiento
print("\n=== RESULTADOS DE ENTRENAMIENTO ===")
print(f"Observaciones: {len(train)}")
print(f"Normales: {(~train['anomalia']).sum()}")
print(f"Anomalias: {train['anomalia'].sum()}")
print(f"Porcentaje: {train['anomalia'].mean()*100:.2f}%")

# Resultados de validación
print("\n=== RESULTADOS DE VALIDACION ===")
print(f"Observaciones: {len(val)}")
print(f"Normales: {(~val['anomalia']).sum()}")
print(f"Anomalias: {val['anomalia'].sum()}")
print(f"Porcentaje: {val['anomalia'].mean()*100:.2f}%")

# Resultados por grupo de tráfico
print("\n=== ANOMALIAS POR GRUPO DE TRAFICO ===")

grupos = val.groupby("grupo_trafico").agg(
    observaciones=("anomalia", "size"),
    anomalias=("anomalia", "sum")
)

grupos["porcentaje"] = (
    grupos["anomalias"]
    / grupos["observaciones"] * 100
).round(2)

print(grupos.to_string())

# Guardar el modelo
archivo_modelo = MODELOS / "modelo_b.joblib"
joblib.dump(modelo, archivo_modelo)

# Guardar los perfiles de normalización
archivo_perfiles = MODELOS / "perfiles_modelo_b.csv"
perfiles.to_csv(archivo_perfiles, index=False)

# Guardar resultados
archivo_resultados = RESULTADOS / "evaluacion_modelo_b.csv"
val.to_csv(archivo_resultados, index=False)

print("\n=== ARCHIVOS GENERADOS ===")
print(f"Modelo: {archivo_modelo.name}")
print(f"Perfiles: {archivo_perfiles.name}")
print(f"Resultados: {archivo_resultados.name}")

print("Entrenamiento y evaluacion finalizados correctamente.")