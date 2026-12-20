
from pathlib import Path
import pandas as pd

# Directorios del proyecto
BASE = Path(__file__).resolve().parent.parent
DATASET = BASE / "dataset"
INSTITUTIONS = DATASET / "institutions" / "agg_1_hour"

# Variables iniciales de estudio
VARIABLES = ["n_flows", "n_packets", "n_bytes"]

# Cargar referencia temporal
times = pd.read_csv(DATASET / "times" / "times_1_hour.csv")
times["time"] = pd.to_datetime(times["time"], utc=True)
times["time_local"] = times["time"].dt.tz_convert("Europe/Prague")

# Cargar calendario
calendar = pd.read_csv(DATASET / "weekends_and_holidays.csv")

# Identificar archivos de instituciones
files = sorted(INSTITUTIONS.glob("*.csv"))

print("\n=== INFORMACION GENERAL ===")
print("Instituciones:", len(files))
print("Intervalos temporales:", len(times))
print("Fecha inicial UTC:", times["time"].min())
print("Fecha final UTC:", times["time"].max())
print("Semanas:", round(len(times) / (24 * 7), 2))
print("Duplicados temporales:", times["id_time"].duplicated().sum())
print("Registros del calendario:", len(calendar))
print("Duplicados del calendario:", calendar.duplicated().sum())

# Cargar y analizar cada institución
results = []
frames = []

valid_times = set(times["id_time"])

for file in files:

    df = pd.read_csv(file)
    institution = int(file.stem)

    observed_times = set(df["id_time"])

    results.append({
        "institution": institution,
        "records": len(df),
        "missing_hours": len(valid_times - observed_times),
        "unknown_hours": len(observed_times - valid_times),
        "duplicates": df["id_time"].duplicated().sum(),
        "null_values": df.isna().sum().sum(),
        "zero_bytes": (df["n_bytes"] == 0).sum(),
        "avg_bytes": df["n_bytes"].mean(),
        "max_bytes": df["n_bytes"].max()
    })

    partial = df[["id_time"] + VARIABLES].copy()
    partial["institution"] = institution
    frames.append(partial)

summary = pd.DataFrame(results)
data = pd.concat(frames, ignore_index=True)

print("\n=== CALIDAD DE LOS DATOS ===")
print("Observaciones esperadas:", len(files) * len(times))
print("Observaciones reales:", len(data))
print("Horas faltantes:", summary["missing_hours"].sum())
print("Horas desconocidas:", summary["unknown_hours"].sum())
print("Registros duplicados:", summary["duplicates"].sum())
print("Valores nulos:", summary["null_values"].sum())
print("Registros con cero bytes:", summary["zero_bytes"].sum())

print("\n=== ESTADISTICAS GENERALES ===")
print(data[VARIABLES].describe().to_string())

print("\n=== 5 INSTITUCIONES CON MAYOR TRAFICO PROMEDIO ===")
print(
    summary.nlargest(5, "avg_bytes")[
        ["institution", "avg_bytes"]
    ].to_string(index=False)
)

print("\n=== 5 INSTITUCIONES CON MENOR TRAFICO PROMEDIO ===")
print(
    summary.nsmallest(5, "avg_bytes")[
        ["institution", "avg_bytes"]
    ].to_string(index=False)
)

maximum = summary["avg_bytes"].max()
minimum = summary["avg_bytes"].min()

print("\n=== DIFERENCIA DE ESCALA ===")
print("Mayor promedio de bytes:", maximum)
print("Menor promedio de bytes:", minimum)

if minimum > 0:
    print("Relacion mayor/menor:", round(maximum / minimum, 2))
else:
    print("Relacion no calculable: promedio minimo igual a cero.")

# Guardar resultados para análisis y documentación
output = BASE / "resultados"
output.mkdir(exist_ok=True)

summary.to_csv(
    output / "resumen_instituciones.csv",
    index=False
)

print("\nArchivo generado: resultados/resumen_instituciones.csv")
print("Exploracion finalizada correctamente.")
