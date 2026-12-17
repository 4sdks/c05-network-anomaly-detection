import pandas as pd
import numpy as np

from training.config import (
    DATASET_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    VARIABLES,
    FEATURES,
    HOURS_PER_WEEK
)


def validate_data(df, name, synthetic=False):

    required = [
        "institution",
        "id_time",
        "time",
        "hora_semana"
    ] + VARIABLES

    if synthetic:
        required += [
            "anomalia_sintetica",
            "tipo_anomalia",
            "id_evento"
        ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: columnas faltantes: {missing}"
        )

    if df.empty:
        raise ValueError(
            f"{name}: conjunto vacio."
        )

    if df.duplicated(
        ["institution", "id_time"]
    ).any():
        raise ValueError(
            f"{name}: registros duplicados."
        )

    if df[
        ["institution", "id_time", "time", "hora_semana"]
        + VARIABLES
    ].isna().any().any():
        raise ValueError(
            f"{name}: existen valores nulos."
        )

    values = df[VARIABLES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: valores no finitos."
        )

    if (values < 0).any():
        raise ValueError(
            f"{name}: valores negativos."
        )

    if not df["hora_semana"].isin(
        range(HOURS_PER_WEEK)
    ).all():
        raise ValueError(
            f"{name}: horas semanales invalidas."
        )

    if synthetic:

        if not df["anomalia_sintetica"].isin(
            [0, 1]
        ).all():
            raise ValueError(
                f"{name}: etiquetas invalidas."
            )

        anomalies = df[
            df["anomalia_sintetica"] == 1
        ]

        if anomalies[
            ["tipo_anomalia", "id_evento"]
        ].isna().any().any():
            raise ValueError(
                f"{name}: anomalías sin tipo o evento."
            )

    print(f"{name}: {len(df):,} registros validos.")


def load_datasets():

    original = pd.read_csv(DATASET_PATH)

    train = original[
        original["conjunto"] == "Entrenamiento"
    ].copy()

    validation = pd.read_csv(VALIDATION_PATH)

    test = pd.read_csv(TEST_PATH)

    validate_data(train, "Entrenamiento")

    validate_data(
        validation,
        "Validacion",
        synthetic=True
    )

    validate_data(
        test,
        "Prueba",
        synthetic=True
    )

    # Verificar separacion temporal
    train_time = pd.to_datetime(
        train["time"], utc=True
    )

    validation_time = pd.to_datetime(
        validation["time"], utc=True
    )

    test_time = pd.to_datetime(
        test["time"], utc=True
    )

    if (
        train_time.isna().any()
        or validation_time.isna().any()
        or test_time.isna().any()
    ):
        raise ValueError(
            "Existen fechas invalidas."
        )

    if train_time.max() >= validation_time.min():
        raise ValueError(
            "Solapamiento entre entrenamiento y validacion."
        )

    if validation_time.max() >= test_time.min():
        raise ValueError(
            "Solapamiento entre validacion y prueba."
        )

    print("Separacion temporal: correcta.")

    return train, validation, test


def build_profiles(train):

    profiles = (
        train.groupby(
            ["institution", "hora_semana"]
        )[VARIABLES]
        .median()
        .reset_index()
    )

    profiles = profiles.rename(
        columns={
            variable: f"{variable}_mediana"
            for variable in VARIABLES
        }
    )

    median_columns = [
        f"{variable}_mediana"
        for variable in VARIABLES
    ]

    values = profiles[
        median_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Perfiles con valores no finitos."
        )

    if (values <= 0).any():
        raise ValueError(
            "Perfiles con medianas no positivas."
        )

    if profiles.duplicated(
        ["institution", "hora_semana"]
    ).any():
        raise ValueError(
            "Perfiles duplicados."
        )

    institutions = profiles[
        "institution"
    ].nunique()

    expected = institutions * HOURS_PER_WEEK

    if len(profiles) != expected:
        raise ValueError(
            "Perfiles historicos incompletos."
        )

    print(f"Instituciones: {institutions}")
    print(f"Perfiles generados: {len(profiles):,}")

    return profiles


def normalize_data(df, profiles):

    normalized = df.merge(
        profiles,
        on=["institution", "hora_semana"],
        how="left",
        validate="many_to_one"
    )

    if len(normalized) != len(df):
        raise ValueError(
            "Cantidad de registros inconsistente."
        )

    for variable in VARIABLES:

        normalized[
            f"{variable}_norm_temporal"
        ] = (
            normalized[variable]
            / normalized[f"{variable}_mediana"]
        )

    values = normalized[
        FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Normalizacion con valores no finitos."
        )

    if (values < 0).any():
        raise ValueError(
            "Normalizacion con valores negativos."
        )

    return normalized


def prepare_datasets():

    print("\n=== CARGA Y VALIDACION DE DATOS ===")

    train, validation, test = load_datasets()

    print("\n=== GENERACION DE PERFILES ===")

    profiles = build_profiles(train)

    print("\n=== NORMALIZACION TEMPORAL ===")

    train = normalize_data(train, profiles)

    validation = normalize_data(
        validation, profiles
    )

    test = normalize_data(test, profiles)

    print("Entrenamiento: correcto.")
    print("Validacion: correcta.")
    print("Prueba: correcta.")

    return train, validation, test, profiles