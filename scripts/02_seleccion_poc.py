from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"

# Cargar el resumen generado en la exploración inicial
df = pd.read_csv(RESULTADOS / "resumen_instituciones.csv")

# Clasificar las instituciones en tres grupos de tráfico
df["grupo_trafico"] = pd.qcut(
    df["avg_bytes"],
    q=3,
    labels=["Bajo", "Medio", "Alto"]
)

# Seleccionar 10 instituciones de cada grupo
seleccion = []

for grupo in ["Bajo", "Medio", "Alto"]:
    muestra = df[df["grupo_trafico"] == grupo].sample(
        n=10,
        random_state=42
    )
    seleccion.append(muestra)

poc = pd.concat(seleccion, ignore_index=True)

# Mostrar las instituciones seleccionadas
print("=== INSTITUCIONES SELECCIONADAS PARA LA POC ===")

print(
    poc[["institution", "avg_bytes", "grupo_trafico"]]
    .to_string(index=False)
)

print("\n=== DISTRIBUCION POR GRUPO ===")
print(poc["grupo_trafico"].value_counts())

print(f"\nTotal de instituciones: {len(poc)}")

# Guardar la selección
archivo = RESULTADOS / "instituciones_poc.csv"
poc.to_csv(archivo, index=False)

print(f"\nArchivo generado: {archivo.name}")
print("Seleccion finalizada correctamente.")