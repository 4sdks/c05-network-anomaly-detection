from pathlib import Path

import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTADOS = BASE_DIR / "resultados"

VARIABLES = ["n_bytes", "n_packets", "n_flows"]

# Semilla para garantizar reproducibilidad
rng = np.random.default_rng(123)

# Cargar el dataset preparado
df = pd.read_csv(RESULTADOS / "dataset_poc.csv")

# Trabajar exclusivamente con el conjunto de prueba
datos = df[df["conjunto"] == "Prueba"].copy()

datos["time"] = pd.to_datetime(datos["time"], utc=True)

datos = datos.sort_values(
    ["institution", "time"]
).reset_index(drop=True)

# Conservar los valores originales
for variable in VARIABLES:

    datos[f"{variable}_original"] = datos[variable]

    datos[variable] = datos[variable].astype(float)

# Incorporar etiquetas de anomalías sintéticas
datos["anomalia_sintetica"] = 0
datos["tipo_anomalia"] = "Sin modificar"
datos["id_evento"] = 0

# Definir escenarios
ESCENARIOS = {
    "Drop": {
        "duracion": 3,
        "factores": np.full(3, 0.05)
    },
    "Spike": {
        "duracion": 1,
        "factores": np.full(1, 5.0)
    },
    "Level_shift": {
        "duracion": 12,
        "factores": np.full(12, 3.0)
    },
    "Ramp": {
        "duracion": 12,
        "factores": np.linspace(1.25, 4.0, 12)
    }
}

eventos = []
id_evento = 0

# Generar eventos para cada institución
for institution in sorted(datos["institution"].unique()):

    indices = datos.index[
        datos["institution"] == institution
    ].to_numpy()

    for tipo, configuracion in ESCENARIOS.items():

        duracion = configuracion["duracion"]
        factores = configuracion["factores"]

        candidatos = rng.permutation(
            len(indices) - duracion + 1
        )

        encontrado = False

        for inicio in candidatos:

            bloque = indices[inicio:inicio + duracion]

            # Evitar superposición de eventos
            if datos.loc[
                bloque, "anomalia_sintetica"
            ].any():
                continue

            # Verificar continuidad temporal
            fechas = datos.loc[bloque, "time"]

            diferencias = fechas.diff().dropna()

            if not (
                diferencias == pd.Timedelta(hours=1)
            ).all():
                continue

            encontrado = True
            break

        if not encontrado:
            raise ValueError(
                f"No se encontro bloque para "
                f"{institution} - {tipo}"
            )

        id_evento += 1

        # Modificar las tres variables de tráfico
        for variable in VARIABLES:

            datos.loc[bloque, variable] = (
                datos.loc[bloque, variable].to_numpy()
                * factores
            ).round()

        # Etiquetar las observaciones modificadas
        datos.loc[bloque, "anomalia_sintetica"] = 1
        datos.loc[bloque, "tipo_anomalia"] = tipo
        datos.loc[bloque, "id_evento"] = id_evento

        # Registrar información del evento
        eventos.append({
            "id_evento": id_evento,
            "institution": institution,
            "grupo_trafico": datos.loc[
                bloque[0], "grupo_trafico"
            ],
            "tipo_anomalia": tipo,
            "inicio": fechas.iloc[0],
            "fin": fechas.iloc[-1],
            "duracion_horas": duracion,
            "factor_inicial": factores[0],
            "factor_final": factores[-1]
        })

# Crear registro de eventos
eventos_df = pd.DataFrame(eventos)

# Mostrar resultados generales
print("=== GENERACION DE ANOMALIAS SINTETICAS ===")

print(f"Instituciones: {datos['institution'].nunique()}")
print(f"Observaciones totales: {len(datos)}")
print(f"Eventos generados: {len(eventos_df)}")

modificadas = datos["anomalia_sintetica"].sum()

print(f"Observaciones modificadas: {modificadas}")
print(f"Observaciones sin modificar: {len(datos)-modificadas}")

print(
    f"Porcentaje de observaciones modificadas: "
    f"{modificadas/len(datos)*100:.2f}%"
)

# Resumen por tipo de anomalía
print("\n=== EVENTOS POR TIPO DE ANOMALIA ===")

resumen = eventos_df.groupby("tipo_anomalia").agg(
    eventos=("id_evento", "count"),
    horas_afectadas=("duracion_horas", "sum")
)

print(resumen.to_string())

# Distribución por grupo de tráfico
print("\n=== EVENTOS POR GRUPO DE TRAFICO ===")

print(
    pd.crosstab(
        eventos_df["grupo_trafico"],
        eventos_df["tipo_anomalia"]
    ).to_string()
)

# Mostrar ejemplos
print("\n=== EJEMPLO DE EVENTOS GENERADOS ===")

print(
    eventos_df[[
        "id_evento",
        "institution",
        "tipo_anomalia",
        "duracion_horas",
        "factor_inicial",
        "factor_final"
    ]].head(8).to_string(index=False)
)

# Guardar dataset con anomalías sintéticas
archivo_datos = RESULTADOS / "dataset_sintetico_prueba.csv"
datos.to_csv(archivo_datos, index=False)

# Guardar registro de eventos
archivo_eventos = RESULTADOS / "eventos_sinteticos_prueba.csv"
eventos_df.to_csv(archivo_eventos, index=False)

print("\n=== ARCHIVOS GENERADOS ===")
print(archivo_datos.name)
print(archivo_eventos.name)

print("Generacion de anomalias finalizada correctamente.")