from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"

VARIABLES = ["n_bytes", "n_packets", "n_flows"]

# Cargar el dataset y los perfiles estadísticos
df = pd.read_csv(RESULTADOS / "dataset_poc.csv")

perfiles = pd.read_csv(
    RESULTADOS / "perfiles_baseline.csv"
)

# Utilizar exclusivamente el conjunto de validación
val = df[df["conjunto"] == "Validacion"].copy()

# Incorporar los perfiles correspondientes
val = val.merge(
    perfiles,
    on=["institution", "hora_semana"],
    how="left",
    validate="many_to_one"
)

# Verificar que todos los registros tengan un perfil
sin_perfil = val["observaciones"].isna().sum()

if sin_perfil > 0:
    raise ValueError(
        f"Existen {sin_perfil} registros sin perfil."
    )

# Detectar valores fuera de los límites estadísticos
for variable in VARIABLES:

    val[f"{variable}_anomalia_baja"] = (
        val[variable] < val[f"{variable}_limite_inferior"]
    )

    val[f"{variable}_anomalia_alta"] = (
        val[variable] > val[f"{variable}_limite_superior"]
    )

    val[f"{variable}_anomalia"] = (
        val[f"{variable}_anomalia_baja"]
        | val[f"{variable}_anomalia_alta"]
    )

# Clasificar como anomalía si alguna variable
# se encuentra fuera de sus límites
val["anomalia_baseline"] = val[
    [f"{v}_anomalia" for v in VARIABLES]
].any(axis=1)

# Calcular resultados generales
total = len(val)
anomalias = int(val["anomalia_baseline"].sum())
normales = total - anomalias

print("=== EVALUACION DE LA LINEA BASE ===")
print(f"Observaciones de validacion: {total}")
print(f"Registros sin perfil: {sin_perfil}")
print(f"Registros normales: {normales}")
print(f"Registros anomalos: {anomalias}")
print(f"Porcentaje de anomalias: {anomalias/total*100:.2f}%")

# Resultados por variable
print("\n=== ANOMALIAS POR VARIABLE ===")

for variable in VARIABLES:

    bajas = val[f"{variable}_anomalia_baja"].sum()
    altas = val[f"{variable}_anomalia_alta"].sum()

    print(f"\n{variable}")
    print(f"Por debajo del limite: {bajas}")
    print(f"Por encima del limite: {altas}")
    print(f"Total: {bajas + altas}")

# Resultados por grupo de tráfico
print("\n=== ANOMALIAS POR GRUPO DE TRAFICO ===")

grupos = val.groupby("grupo_trafico").agg(
    observaciones=("anomalia_baseline", "size"),
    anomalias=("anomalia_baseline", "sum")
)

grupos["porcentaje"] = (
    grupos["anomalias"]
    / grupos["observaciones"] * 100
).round(2)

print(grupos.to_string())

# Resultados según el tipo de día
print("\n=== ANOMALIAS SEGUN TIPO DE DIA ===")

val["tipo_dia"] = "Laborable"

val.loc[
    val["es_fin_semana"] == 1, "tipo_dia"
] = "Fin de semana"

val.loc[
    val["es_feriado"] == 1, "tipo_dia"
] = "Feriado"

dias = val.groupby("tipo_dia").agg(
    observaciones=("anomalia_baseline", "size"),
    anomalias=("anomalia_baseline", "sum")
)

dias["porcentaje"] = (
    dias["anomalias"]
    / dias["observaciones"] * 100
).round(2)

print(dias.to_string())

# Guardar resultados
archivo = RESULTADOS / "evaluacion_baseline.csv"
val.to_csv(archivo, index=False)

print(f"\nArchivo generado: {archivo.name}")
print("Evaluacion de baseline finalizada correctamente.")