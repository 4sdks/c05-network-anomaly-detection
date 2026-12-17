from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from training.config import FEATURES


def evaluate_model(model, threshold, data, name):

    print(f"\n=== EVALUACION: {name.upper()} ===")

    evaluation = data.copy()

    X = evaluation[FEATURES]

    y_true = evaluation["anomalia_sintetica"]

    # Calcular puntajes y clasificaciones
    start = perf_counter()

    scores = -model.score_samples(X)

    if not np.isfinite(scores).all():
        raise ValueError(
            "Puntajes de evaluacion no finitos."
        )

    predictions = (
        scores > threshold
    ).astype(int)

    evaluation_time = perf_counter() - start

    evaluation["score"] = scores

    evaluation["prediccion"] = predictions

    # Matriz de confusion
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Metricas por observacion
    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else None
    )

    # Seleccionar anomalias sinteticas
    synthetic = evaluation[
        evaluation["anomalia_sintetica"] == 1
    ].copy()

    if synthetic.empty:
        raise ValueError(
            "No existen anomalias sinteticas."
        )

    # Recall por tipo de anomalia
    recall_by_type = (
        synthetic.groupby("tipo_anomalia")
        ["prediccion"]
        .mean()
        .to_dict()
    )

    # Recall por grupo de trafico
    recall_by_group = (
        synthetic.groupby("grupo_trafico")
        ["prediccion"]
        .mean()
        .to_dict()
    )

    # Preparar evaluacion temporal de eventos
    synthetic["time"] = pd.to_datetime(
        synthetic["time"],
        utc=True
    )

    events = []

    for event_id, event in synthetic.groupby(
        "id_evento"
    ):

        event = event.sort_values("time")

        event_start = event["time"].iloc[0]

        detected_rows = event[
            event["prediccion"] == 1
        ]

        detected = not detected_rows.empty

        delay_hours = None

        if detected:

            first_detection = (
                detected_rows["time"].iloc[0]
            )

            delay_hours = (
                first_detection - event_start
            ).total_seconds() / 3600

        events.append({
            "event_id": str(event_id),
            "institution": int(
                event["institution"].iloc[0]
            ),
            "type": str(
                event["tipo_anomalia"].iloc[0]
            ),
            "detected": detected,
            "delay_hours": delay_hours
        })

    events_df = pd.DataFrame(events)

    total_events = len(events_df)

    detected_events = int(
        events_df["detected"].sum()
    )

    event_detection_rate = (
        detected_events / total_events
    )

    detected_delays = events_df.loc[
        events_df["detected"],
        "delay_hours"
    ]

    mean_delay = (
        float(detected_delays.mean())
        if detected_events > 0
        else None
    )

    event_recall_by_type = (
        events_df.groupby("type")
        ["detected"]
        .mean()
        .to_dict()
    )

    # Consolidar metricas
    metrics = {
        "dataset": name,
        "observations": len(evaluation),
        "synthetic_anomalies": len(synthetic),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives_apparent": int(fp),
        "false_negatives": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr_aparente": (
            float(fpr)
            if fpr is not None
            else None
        ),
        "recall_by_type": {
            str(k): float(v)
            for k, v in recall_by_type.items()
        },
        "recall_by_group": {
            str(k): float(v)
            for k, v in recall_by_group.items()
        },
        "events_total": total_events,
        "events_detected": detected_events,
        "event_detection_rate": float(
            event_detection_rate
        ),
        "event_recall_by_type": {
            str(k): float(v)
            for k, v in event_recall_by_type.items()
        },
        "mean_detection_delay_hours": mean_delay,
        "evaluation_time_seconds": evaluation_time,
        "evaluation_type": "synthetic_anomalies"
    }

    # Mostrar resultados
    print(f"Observaciones: {len(evaluation):,}")
    print(f"Anomalias sinteticas: {len(synthetic):,}")

    print("\nMatriz de confusion:")

    print(f"TP: {tp:,}")
    print(f"TN: {tn:,}")
    print(f"FP aparentes: {fp:,}")
    print(f"FN: {fn:,}")

    print("\nMetricas generales:")

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

    if fpr is not None:
        print(f"FPR aparente: {fpr:.4f}")

    print("\nRecall por tipo de anomalia:")

    for key, value in recall_by_type.items():
        print(f"{key}: {value * 100:.2f}%")

    print("\nRecall por grupo de trafico:")

    for key, value in recall_by_group.items():
        print(f"{key}: {value * 100:.2f}%")

    print("\nDeteccion por evento:")

    print(
        f"Eventos detectados: "
        f"{detected_events}/{total_events}"
    )

    print(
        f"Tasa de deteccion: "
        f"{event_detection_rate * 100:.2f}%"
    )

    if mean_delay is not None:
        print(
            f"Demora promedio: "
            f"{mean_delay:.4f} horas"
        )
    else:
        print("Demora promedio: no disponible")

    print("\nDeteccion de eventos por tipo:")

    for key, value in event_recall_by_type.items():
        print(f"{key}: {value * 100:.2f}%")

    print(
        f"\nTiempo de evaluacion: "
        f"{evaluation_time:.4f} segundos"
    )

    return metrics, evaluation, events_df