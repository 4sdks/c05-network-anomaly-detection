from training.comparison import compare_versions

import hashlib

import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import IsolationForest

from training.config import FEATURES

from training.data import (
    build_profiles,
    normalize_data
)

from training.trainer import train_model

from training.registry import (
    calculate_sha256,
    validate_version
)


@pytest.fixture
def sample_data():

    rows = []

    for institution in range(2):

        factor = 10 ** institution

        for hora_semana in range(168):

            for value in (1, 2, 3):

                rows.append({
                    "institution": institution,
                    "hora_semana": hora_semana,
                    "n_bytes": value * 100 * factor,
                    "n_packets": value * 10 * factor,
                    "n_flows": value * factor
                })

    return pd.DataFrame(rows)


def test_build_profiles(sample_data):

    profiles = build_profiles(sample_data)

    assert len(profiles) == 336

    profile = profiles.loc[
        (profiles["institution"] == 0)
        & (profiles["hora_semana"] == 10)
    ].iloc[0]

    assert profile["n_bytes_mediana"] == 200
    assert profile["n_packets_mediana"] == 20
    assert profile["n_flows_mediana"] == 2


def test_normalize_data(sample_data):

    profiles = build_profiles(sample_data)

    normalized = normalize_data(
        sample_data,
        profiles
    )

    assert len(normalized) == len(sample_data)

    assert all(
        feature in normalized.columns
        for feature in FEATURES
    )

    for feature in FEATURES:

        variable = feature.replace(
            "_norm_temporal", ""
        )

        expected = (
            normalized[variable]
            / normalized.groupby(
                ["institution", "hora_semana"]
            )[variable].transform("median")
        )

        assert np.allclose(
            normalized[feature].to_numpy(),
            expected.to_numpy()
        )


def test_train_model():

    rng = np.random.default_rng(42)

    data = pd.DataFrame(
        rng.uniform(0.5, 1.5, size=(300, 3)),
        columns=FEATURES
    )

    model, threshold, metrics = train_model(data)

    assert isinstance(model, IsolationForest)

    assert np.isfinite(threshold)

    assert 0 < threshold < 1

    assert metrics["observations"] == 300

    assert metrics["fit_time_seconds"] >= 0

    assert model.feature_names_in_.tolist() == FEATURES


@pytest.mark.parametrize(
    "version",
    [
        "1.4.0",
        "v1",
        "v1.4",
        "version1",
        "../v1.4.0",
        ""
    ]
)
def test_invalid_version(version):

    with pytest.raises(ValueError):

        validate_version(version)


def test_duplicate_version(tmp_path, monkeypatch):

    monkeypatch.setattr(
        "training.registry.ARTIFACTS_DIR",
        tmp_path
    )

    (tmp_path / "v1.0.0").mkdir()

    with pytest.raises(
        (ValueError, FileExistsError)
    ):

        validate_version("v1.0.0")


def test_calculate_sha256(tmp_path):

    artifact = tmp_path / "artifact.txt"

    content = b"Modelo C05 - prueba de integridad"

    artifact.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_sha256(artifact) == expected


def test_modified_artifact(tmp_path):

    artifact = tmp_path / "artifact.txt"

    artifact.write_bytes(b"Contenido original")

    original_hash = calculate_sha256(artifact)

    artifact.write_bytes(b"Contenido modificado")

    modified_hash = calculate_sha256(artifact)

    assert original_hash != modified_hash


def test_incomplete_profiles(sample_data):

    incomplete_data = sample_data.loc[
        sample_data["hora_semana"] != 167
    ].copy()

    with pytest.raises(
        ValueError,
        match="Perfiles historicos incompletos"
    ):

        build_profiles(incomplete_data)
        
        

@pytest.fixture
def reference_metrics(monkeypatch):

    metrics = {
        "f1": 0.30,
        "event_detection_rate": 0.83333333,
        "fpr_aparente": 0.0438,
        "mean_detection_delay_hours": 2.08
    }

    monkeypatch.setattr(
        "training.comparison.load_reference_metrics",
        lambda version: metrics.copy()
    )

    return metrics


def test_equivalent_model(reference_metrics):

    result = compare_versions(
        candidate_metrics=reference_metrics.copy(),
        candidate_version="v2.0.0",
        reference_version="v1.0.0"
    )

    assert result["accepted"] is True
    assert result["equivalent"] is True
    assert result["status"] == "equivalent"
    assert result["criteria_passed"] == 4
    assert result["automatic_promotion"] is False


def test_improved_model(reference_metrics):

    candidate = {
        "f1": 0.35,
        "event_detection_rate": 0.90,
        "fpr_aparente": 0.03,
        "mean_detection_delay_hours": 1.80
    }

    result = compare_versions(
        candidate_metrics=candidate,
        candidate_version="v2.0.0",
        reference_version="v1.0.0"
    )

    assert result["accepted"] is True
    assert result["equivalent"] is False
    assert result["status"] == "accepted"
    assert result["criteria_passed"] == 4
    assert result["automatic_promotion"] is False


@pytest.mark.parametrize(
    "metric, value",
    [
        ("f1", 0.25),
        ("event_detection_rate", 0.75),
        ("fpr_aparente", 0.06),
        ("mean_detection_delay_hours", 2.50)
    ]
)
def test_degraded_model(
    reference_metrics,
    metric,
    value
):

    candidate = reference_metrics.copy()

    candidate[metric] = value

    result = compare_versions(
        candidate_metrics=candidate,
        candidate_version="v2.0.0",
        reference_version="v1.0.0"
    )

    assert result["accepted"] is False
    assert result["equivalent"] is False
    assert result["status"] == "rejected"
    assert result["criteria_passed"] == 3
    assert result["criteria"][metric]["passed"] is False
    assert result["automatic_promotion"] is False


def test_acceptable_detection_delay(reference_metrics):

    candidate = reference_metrics.copy()

    candidate["mean_detection_delay_hours"] = 2.288

    result = compare_versions(
        candidate_metrics=candidate,
        candidate_version="v2.0.0",
        reference_version="v1.0.0"
    )

    assert result["accepted"] is True
    assert result["equivalent"] is False
    assert result["status"] == "accepted"
    assert result["criteria_passed"] == 4
    assert result["automatic_promotion"] is False


def test_missing_metric(reference_metrics):

    candidate = reference_metrics.copy()

    del candidate["f1"]

    with pytest.raises(
        ValueError,
        match="Metrica no disponible"
    ):

        compare_versions(
            candidate_metrics=candidate,
            candidate_version="v2.0.0",
            reference_version="v1.0.0"
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_metric(
    reference_metrics,
    value
):

    candidate = reference_metrics.copy()

    candidate["f1"] = value

    with pytest.raises(
        ValueError,
        match="Metrica no finita"
    ):

        compare_versions(
            candidate_metrics=candidate,
            candidate_version="v2.0.0",
            reference_version="v1.0.0"
        )


def test_same_version(reference_metrics):

    with pytest.raises(
        ValueError,
        match="Las versiones deben ser diferentes"
    ):

        compare_versions(
            candidate_metrics=reference_metrics.copy(),
            candidate_version="v1.0.0",
            reference_version="v1.0.0"
        )
