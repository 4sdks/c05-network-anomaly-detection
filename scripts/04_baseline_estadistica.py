from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"

VARIABLES = ["n_bytes", "n_packets", "n_flows"]
FACTOR_IQR = 1.5

# Cargar el dataset preparado
df = pd.read_csv(RESULTADOS / "dataset_poc.csv")

# Utilizar exclusivamente los datos de entrenamiento
train = df[df["conjunto"] == "Entrenamiento"].copy()

# Construir perfiles por institución y hora de la semana
perfiles = train.groupby(
    ["institution", "hora_semana"]
).size().reset_index(name="observaciones")

for variable in VARIABLES:

    estadisticas = train.groupby(
        ["institution", "hora_semana"]
    )[variable].agg(
        mediana="median",
        q1=lambda x: x.quantile(0.25),
        q3=lambda x: x.quantile(0.75)
    ).reset_index()

    estadisticas["iqr"] = (
        estadisticas["q3"] - estadisticas["q1"]
    )

    estadisticas["limite_inferior"] = (
        estadisticas["q1"]
        - FACTOR_IQR * estadisticas["iqr"]
    ).clip(lower=0)

    estadisticas["limite_superior"] = (
        estadisticas["q3"]
        + FACTOR_IQR * estadisticas["iqr"]
    )

    # Identificar las estadísticas de cada variable
    estadisticas = estadisticas.rename(
        columns={
            columna: f"{variable}_{columna}"
            for columna in estadisticas.columns
            if columna not in [
                "institution", "hora_semana"
            ]
        }
    )

    perfiles = perfiles.merge(
        estadisticas,
        on=["institution", "hora_semana"],
        validate="one_to_one"
    )

# Mostrar resultados
print("=== LINEA BASE ESTADISTICA ===")

print(f"Observaciones de entrenamiento: {len(train)}")
print(f"Instituciones: {train['institution'].nunique()}")
print(f"Perfiles generados: {len(perfiles)}")
print(f"Perfiles esperados: {30 * 168}")
print(f"Factor IQR: {FACTOR_IQR}")

print("\n=== OBSERVACIONES POR PERFIL ===")
print(perfiles["observaciones"].describe())

print("\n=== PERFILES CON IQR IGUAL A CERO ===")

for variable in VARIABLES:
    cantidad = (
        perfiles[f"{variable}_iqr"] == 0
    ).sum()

    print(f"{variable}: {cantidad}")

print("\n=== EJEMPLO DE PERFILES DE TRAFICO ===")

print(
    perfiles[[
        "institution",
        "hora_semana",
        "observaciones",
        "n_bytes_mediana",
        "n_bytes_limite_inferior",
        "n_bytes_limite_superior"
    ]].head(10).to_string(index=False)
)

# Guardar los perfiles estadísticos
archivo = RESULTADOS / "perfiles_baseline.csv"
perfiles.to_csv(archivo, index=False)

print(f"\nArchivo generado: {archivo.name}")
print("Construccion de baseline finalizada correctamente.")