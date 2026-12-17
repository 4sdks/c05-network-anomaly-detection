import argparse
import sys

from time import perf_counter

from training.config import (
    MODEL_NAME,
    REFERENCE_VERSION
)

from training.data import prepare_datasets

from training.trainer import train_model

from training.evaluation import evaluate_model

from training.comparison import compare_versions

from training.registry import (
    validate_version,
    register_model
)

from database.connection import check_connection

from database.training_service import register_training_cycle


def run_training(version, reference_version):

    start = perf_counter()

    print("=" * 65)
    print("SERVICIO DE ENTRENAMIENTO DE MODELOS")
    print("=" * 65)

    print(f"Modelo: {MODEL_NAME}")
    print(f"Nueva version: {version}")
    print(f"Version de referencia: {reference_version}")

    # Validar disponibilidad de la nueva version
    validate_version(version)

    if version == reference_version:

        raise ValueError(
            "La nueva version debe ser diferente "
            "de la version de referencia."
        )

    # Verificar disponibilidad de PostgreSQL
    check_connection()

    print("\nConexion con PostgreSQL: OK")
    
    # Preparar los conjuntos de datos
    train, validation, test, profiles = (
        prepare_datasets()
    )

    # Entrenar el modelo
    model, threshold, training_metrics = (
        train_model(train)
    )

    # Evaluar el conjunto de validacion
    validation_metrics, validation_predictions, \
        validation_events = evaluate_model(
            model,
            threshold,
            validation,
            "Validacion"
        )

    # Evaluar el conjunto de prueba
    test_metrics, test_predictions, \
        test_events = evaluate_model(
            model,
            threshold,
            test,
            "Prueba"
        )

    # Comparar con la version de referencia
    comparison = compare_versions(
        test_metrics,
        version,
        reference_version
    )

    # Registrar la nueva version
    metadata = register_model(
        version=version,
        model=model,
        threshold=threshold,
        profiles=profiles,
        training_metrics=training_metrics,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        comparison=comparison
    )
    
    # Registrar modelo y entrenamiento en PostgreSQL
    try:

        registration = register_training_cycle(
            version=version,
            status=metadata["status"]
        )

    except Exception:

        print(
            f"\nLos artefactos de {version} fueron "
            "generados correctamente.",
            file=sys.stderr
        )

        print(
            "No se pudo confirmar el registro en PostgreSQL.",
            file=sys.stderr
        )

        print(
            "Los artefactos se conservaron para "
            "su posterior recuperacion.",
            file=sys.stderr
        )

        raise

    total_time = perf_counter() - start

    # Resumen final de la ejecucion
    print("\n" + "=" * 65)
    print("RESUMEN DEL CICLO DE ENTRENAMIENTO")
    print("=" * 65)

    print(f"Modelo: {MODEL_NAME}")

    print(f"Version registrada: {version}")

    print(
        "Training run ID:",
        metadata["training_run_id"]
    )

    print(
        "Observaciones de entrenamiento:",
        f"{len(train):,}"
    )

    print(
        "Observaciones de validacion:",
        f"{len(validation):,}"
    )

    print(
        "Observaciones de prueba:",
        f"{len(test):,}"
    )

    print(f"Perfiles historicos: {len(profiles):,}")

    print(f"Umbral: {threshold:.16f}")

    print(
        f"F1 validacion: "
        f"{validation_metrics['f1']:.4f}"
    )

    print(
        f"F1 prueba: "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        f"Deteccion de eventos en prueba: "
        f"{test_metrics['event_detection_rate'] * 100:.2f}%"
    )

    print(
        f"FPR aparente en prueba: "
        f"{test_metrics['fpr_aparente'] * 100:.2f}%"
    )

    print(
        f"Criterios cumplidos: "
        f"{comparison['criteria_passed']}/"
        f"{comparison['criteria_total']}"
    )

    print(
        f"Resultado de comparacion: "
        f"{comparison['status']}"
    )

    print(
        f"Estado de la version: "
        f"{metadata['status']}"
    )

    print(
        f"Tiempo de entrenamiento: "
        f"{training_metrics['fit_time_seconds']:.4f} "
        "segundos"
    )

    print(
        f"Tiempo total del ciclo: "
        f"{total_time:.4f} segundos"
    )

    print(
        "Modelo registrado en PostgreSQL:",
        "SI" if registration["model_registered"] else "NO"
    )

    print(
        "Entrenamiento registrado en PostgreSQL:",
        "SI" if registration["training_registered"] else "NO"
    )

    print(
        "Transaccion confirmada:",
        "SI" if registration["transaction_committed"] else "NO"
    )
    
    print("Promocion automatica: NO")

    print("\nCICLO FINALIZADO CORRECTAMENTE")

    print("=" * 65)

    return metadata


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Servicio de entrenamiento, evaluacion "
            "y registro del Modelo C05."
        )
    )

    parser.add_argument(
        "--version",
        required=True,
        help="Nueva version del modelo. Ejemplo: v1.1.0"
    )

    parser.add_argument(
        "--reference-version",
        default=REFERENCE_VERSION,
        help="Version utilizada como referencia."
    )

    args = parser.parse_args()

    try:

        run_training(
            args.version,
            args.reference_version
        )

        return 0

    except Exception as error:

        print(
            f"\nERROR: {type(error).__name__}: {error}",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())