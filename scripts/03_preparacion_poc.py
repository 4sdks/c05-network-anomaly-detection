from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET = BASE_DIR / "dataset"
RESULTADOS = BASE_DIR / "resultados"

# Cargar las instituciones seleccionadas
instituciones = pd.read_csv(
    RESULTADOS / "instituciones_poc.csv"
)

# Cargar las referencias temporales
tiempos = pd.read_csv(
    DATASET / "times" / "times_1_hour.csv"
)

tiempos["time"] = pd.to_datetime(
    tiempos["time"], utc=True
)

# Convertir a la zona horaria de República Checa
tiempos["fecha_local"] = tiempos["time"].dt.tz_convert(
    "Europe/Prague"
)

# Incorporar variables temporales
tiempos["hora"] = tiempos["fecha_local"].dt.hour
tiempos["dia_semana"] = tiempos["fecha_local"].dt.day_of_week

tiempos["hora_semana"] = (
    tiempos["dia_semana"] * 24 + tiempos["hora"]
)

tiempos["fecha"] = tiempos["fecha_local"].dt.date

# Cargar calendario de feriados
calendario = pd.read_csv(
    DATASET / "weekends_and_holidays.csv"
)

calendario["Date"] = pd.to_datetime(
    calendario["Date"]
).dt.date

feriados = set(
    calendario.loc[
        calendario["Type"] == "Holiday", "Date"
    ]
)

tiempos["es_feriado"] = (
    tiempos["fecha"].isin(feriados).astype(int)
)

tiempos["es_fin_semana"] = (
    tiempos["dia_semana"] >= 5
).astype(int)

# Cargar los registros de cada institución
registros = []

for _, fila in instituciones.iterrows():

    institution = int(fila["institution"])

    archivo = (
        DATASET / "institutions" / "agg_1_hour"
        / f"{institution}.csv"
    )

    df = pd.read_csv(
        archivo,
        usecols=[
            "id_time",
            "n_bytes",
            "n_packets",
            "n_flows"
        ]
    )

    df["institution"] = institution
    df["grupo_trafico"] = fila["grupo_trafico"]

    registros.append(df)

# Unificar los registros
poc = pd.concat(registros, ignore_index=True)

# Vincular los registros con las fechas
poc = poc.merge(
    tiempos,
    on="id_time",
    how="left",
    validate="many_to_one"
)

# Ordenar cronológicamente
poc = poc.sort_values(
    ["time", "institution"]
).reset_index(drop=True)

# Definir los cortes temporales
inicio = tiempos["time"].min()

fin_train = inicio + pd.Timedelta(weeks=28)
fin_val = inicio + pd.Timedelta(weeks=34)

# Asignar conjuntos
poc["conjunto"] = "Prueba"

poc.loc[
    poc["time"] < fin_val, "conjunto"
] = "Validacion"

poc.loc[
    poc["time"] < fin_train, "conjunto"
] = "Entrenamiento"

# Mostrar resultados
print("=== DATASET DE LA POC ===")
print(f"Instituciones: {poc['institution'].nunique()}")
print(f"Total de observaciones: {len(poc)}")
print(f"Fecha inicial: {poc['time'].min()}")
print(f"Fecha final: {poc['time'].max()}")
print(f"Registros sin fecha: {poc['time'].isna().sum()}")

print("\n=== DIVISION TEMPORAL ===")

for conjunto in ["Entrenamiento", "Validacion", "Prueba"]:

    datos = poc[poc["conjunto"] == conjunto]

    print(f"\n{conjunto}")
    print(f"Observaciones: {len(datos)}")
    print(f"Desde: {datos['time'].min()}")
    print(f"Hasta: {datos['time'].max()}")
    print(f"Porcentaje: {len(datos)/len(poc)*100:.2f}%")

print("\n=== VARIABLES DEL DATASET ===")

for columna in poc.columns:
    print(columna)

# Guardar dataset preparado
archivo = RESULTADOS / "dataset_poc.csv"
poc.to_csv(archivo, index=False)

print(f"\nArchivo generado: {archivo.name}")
print("Preparacion finalizada correctamente.")