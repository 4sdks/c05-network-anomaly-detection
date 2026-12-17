import json
import math

import pandas as pd

from training.config import (
    ARTIFACTS_DIR,
    REFERENCE_VERSION,
    REFERENCE_METRICS_PATH,
    REFERENCE_EVENTS_PATH,
    METRIC_TOLERANCE,
    MAX_DELAY_INCREASE
)


def load_reference_metrics(
    version=REFERENCE_VERSION
):

    metadata_path = (
        ARTIFACTS_DIR
        / version
        / "metadata.json"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"No existe la version {version}."
        )

    with open(
        metadata_path,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata["model_version"] != version:
        raise ValueError(
            "Version de referencia inconsistente."
        )

    # Las nuevas versiones incluiran
    # directamente las metricas de prueba
    if "test_metrics" in metadata:

        return metadata["test_metrics"]

    # Compatibilidad con la version inicial
    if version != "v1.0.0":

        raise ValueError(
            "La version no posee metricas de prueba."
        )

    metrics_df = pd.read_csv(
        REFERENCE_METRICS_PATH
    )

    events_df = pd.read_csv(
        REFERENCE_EVENTS_PATH
    )

    metrics_row = metrics_df[
        metrics_df["metodo"] == "C05"
    ]

    events_row = events_df[
        events_df["metodo"] == "C05"
    ]

    if (
        len(metrics_row) != 1
        or len(events_row) != 1
    ):

        raise ValueError(
            "Resultados de referencia inconsistentes."
        )

    metrics_row = metrics_row.iloc[0]

    events_row = events_row.iloc[0]

    return {
        "precision": float(
            metrics_row["precision"]
        ),
        "recall": float(
            metrics_row["recall"]
        ),
        "f1": float(
            metrics_row["f1"]
        ),
        "fpr_aparente": float(
            metrics_row["fpr_aparente"]
        ),
        "events_total": int(
            events_row["eventos"]
        ),
        "events_detected": int(
            events_row["detectados"]
        ),
        "event_detection_rate": float(
            events_row["tasa_deteccion"]
        ),
        "mean_detection_delay_hours": float(
            events_row["demora_promedio"]
        )
    }


def compare_versions(
    candidate_metrics,
    candidate_version,
    reference_version=REFERENCE_VERSION
):

    print("\n=== COMPARACION DE VERSIONES ===")

    if candidate_version == reference_version:

        raise ValueError(
            "Las versiones deben ser diferentes."
        )

    reference = load_reference_metrics(
        reference_version
    )

    print(f"Referencia: {reference_version}")

    print(f"Candidata: {candidate_version}")

    criteria = {
        "f1": "higher",
        "event_detection_rate": "higher",
        "fpr_aparente": "lower",
        "mean_detection_delay_hours": "delay"
    }

    results = {}

    for metric, direction in criteria.items():

        old_value = reference.get(metric)

        new_value = candidate_metrics.get(metric)

        if (
            old_value is None
            or new_value is None
        ):

            raise ValueError(
                f"Metrica no disponible: {metric}"
            )

        old_value = float(old_value)

        new_value = float(new_value)

        if not (
            math.isfinite(old_value)
            and math.isfinite(new_value)
        ):

            raise ValueError(
                f"Metrica no finita: {metric}"
            )

        difference = new_value - old_value

        if direction == "higher":

            limit = old_value

            passed = (
                new_value >=
                limit - METRIC_TOLERANCE
            )

        elif direction == "lower":

            limit = old_value

            passed = (
                new_value <=
                limit + METRIC_TOLERANCE
            )

        else:

            limit = old_value * (
                1 + MAX_DELAY_INCREASE
            )

            passed = (
                new_value <=
                limit + METRIC_TOLERANCE
            )

        results[metric] = {
            "reference": old_value,
            "candidate": new_value,
            "difference": difference,
            "acceptance_limit": limit,
            "passed": bool(passed)
        }

        status = (
            "CUMPLE"
            if passed
            else "NO CUMPLE"
        )

        print(f"\n{metric}")

        print(
            f"  Referencia: {old_value:.8f}"
        )

        print(
            f"  Candidata:  {new_value:.8f}"
        )

        print(
            f"  Diferencia: {difference:+.8f}"
        )

        print(
            f"  Limite:     {limit:.8f}"
        )

        print(f"  Resultado:  {status}")

    passed_count = sum(
        item["passed"]
        for item in results.values()
    )

    accepted = (
        passed_count == len(criteria)
    )

    equivalent = all(
        math.isclose(
            item["reference"],
            item["candidate"],
            rel_tol=0,
            abs_tol=METRIC_TOLERANCE
        )
        for item in results.values()
    )

    if equivalent:

        status = "equivalent"

    elif accepted:

        status = "accepted"

    else:

        status = "rejected"

    comparison = {
        "reference_version": reference_version,
        "candidate_version": candidate_version,
        "criteria_total": len(criteria),
        "criteria_passed": passed_count,
        "accepted": accepted,
        "equivalent": equivalent,
        "status": status,
        "metric_tolerance": METRIC_TOLERANCE,
        "max_delay_increase": MAX_DELAY_INCREASE,
        "criteria": results,
        "automatic_promotion": False
    }

    print("\n=== RESULTADO DE LA COMPARACION ===")

    print(
        f"Criterios cumplidos: "
        f"{passed_count}/{len(criteria)}"
    )

    print(
        "Metricas aceptables:",
        "SI" if accepted else "NO"
    )

    print(
        "Metricas equivalentes:",
        "SI" if equivalent else "NO"
    )

    print("Estado:", status)

    print("Promocion automatica: NO")

    return comparison