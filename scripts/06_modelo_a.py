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

X_train = train[VARIABLES]
X_val = val[VARIABLES]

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

# Evaluar sobre entrenamiento
train["prediccion"] = modelo.predict(X_train)
train["anomalia"] = train["prediccion"] == -1

# Evaluar sobre validación
inicio = perf_counter()

val["prediccion"] = modelo.predict(X_val)

tiempo_inferencia = perf_counter() - inicio

val["anomalia"] = val["prediccion"] == -1

# Obtener puntuación de anomalía
# Un valor mayor representa mayor anomalía
val["score_anomalia"] = -modelo.score_samples(X_val)

# Información general
print("=== MODELO A - ISOLATION FOREST ===")
print("Metodologia: valores originales")
print(f"Variables: {VARIABLES}")
print(f"Arboles: {modelo.n_estimators}")
print(f"Contaminacion: {modelo.contamination}")
print(f"Muestras por arbol: {modelo.max_samples_}")
print(f"Random state: {modelo.random_state}")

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

# Guardar el modelo entrenado
archivo_modelo = MODELOS / "modelo_a.joblib"

joblib.dump(modelo, archivo_modelo)

# Guardar resultados de validación
archivo_resultados = RESULTADOS / "evaluacion_modelo_a.csv"

val.to_csv(archivo_resultados, index=False)

print("\n=== ARCHIVOS GENERADOS ===")
print(f"Modelo: {archivo_modelo.name}")
print(f"Resultados: {archivo_resultados.name}")

print("Entrenamiento y evaluacion finalizados correctamente.")