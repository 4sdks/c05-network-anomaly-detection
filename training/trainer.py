from time import perf_counter
from datetime import datetime, timezone

import numpy as np

from sklearn.ensemble import IsolationForest

from training.config import (
    MODEL_NAME,
    MODEL_PARAMS,
    FEATURES,
    REFERENCE_CONTAMINATION
)


def train_model(train):

    print("\n=== ENTRENAMIENTO DEL MODELO ===")

    # Seleccionar las variables normalizadas
    X_train = train[FEATURES].copy()

    print(f"Modelo: {MODEL_NAME}")
    print(f"Observaciones: {len(X_train):,}")
    print(f"Variables: {len(FEATURES)}")

    # Validar datos de entrenamiento
    if X_train.empty:
        raise ValueError(
            "Conjunto de entrenamiento vacio."
        )

    values = X_train.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Datos de entrenamiento no finitos."
        )

    if (values < 0).any():
        raise ValueError(
            "Datos de entrenamiento negativos."
        )

    # Configurar el modelo
    model = IsolationForest(**MODEL_PARAMS)

    # Registrar inicio del entrenamiento
    started_at = datetime.now(timezone.utc)

    start = perf_counter()

    # Entrenar el modelo
    model.fit(X_train)

    fit_time = perf_counter() - start

    # Registrar finalizacion del entrenamiento
    finished_at = datetime.now(timezone.utc)

    print(
        f"Tiempo de entrenamiento: "
        f"{fit_time:.4f} segundos"
    )

    # Calcular puntajes de entrenamiento
    start = perf_counter()

    scores = -model.score_samples(X_train)

    scoring_time = perf_counter() - start

    if not np.isfinite(scores).all():
        raise ValueError(
            "Puntajes de entrenamiento no finitos."
        )

    # Calcular umbral exclusivamente
    # con datos de entrenamiento
    threshold = float(
        np.quantile(
            scores,
            1 - REFERENCE_CONTAMINATION
        )
    )

    # Clasificar observaciones
    predictions = (
        scores > threshold
    ).astype(int)

    anomalies = int(predictions.sum())

    normal = len(predictions) - anomalies

    anomaly_rate = anomalies / len(predictions)

    # Consolidar indicadores de entrenamiento
    metrics = {
        "observations": len(X_train),
        "features": len(FEATURES),
        "normal_observations": normal,
        "anomalous_observations": anomalies,
        "anomaly_rate": float(anomaly_rate),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "threshold": threshold,
        "reference_contamination": (
            REFERENCE_CONTAMINATION
        ),
        "fit_time_seconds": fit_time,
        "scoring_time_seconds": scoring_time,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "device": "CPU"
    }

    print("\n=== RESULTADOS DEL ENTRENAMIENTO ===")

    print(f"Umbral: {threshold:.16f}")

    print(f"Observaciones normales: {normal:,}")

    print(f"Observaciones anomalas: {anomalies:,}")

    print(
        f"Tasa de anomalias: "
        f"{anomaly_rate * 100:.4f}%"
    )

    print(f"Score minimo: {scores.min():.8f}")

    print(f"Score maximo: {scores.max():.8f}")

    print(f"Score promedio: {scores.mean():.8f}")

    print(
        f"Desviacion estandar: "
        f"{scores.std():.8f}"
    )

    print(
        f"Tiempo de calculo de scores: "
        f"{scoring_time:.4f} segundos"
    )

    print("\nEntrenamiento finalizado correctamente.")

    return model, threshold, metrics