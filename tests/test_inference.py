
import pytest

from app.inference import InferenceEngine


# ==================================================
# CONFIGURACION DEL ENTORNO DE PRUEBAS
# ==================================================

@pytest.fixture(scope="module")
def engine():

    return InferenceEngine()


@pytest.fixture
def normal_data():

    return {
        "institution": 0,
        "timestamp": "2023-10-09T00:00:00Z",
        "n_bytes": 22650855016,
        "n_packets": 24425836,
        "n_flows": 493287
    }


# ==================================================
# PRUEBA DE CARGA DEL MODELO
# ==================================================

def test_model_loading(engine):

    assert engine.ready is True

    assert engine.model_version == "v1.0.0"

    assert len(engine.institutions) == 30

    assert len(engine.profiles) == 5040

    assert engine.threshold == pytest.approx(
        0.5499799204092015
    )


# ==================================================
# PRUEBA DE OBSERVACION NORMAL
# ==================================================

def test_normal_prediction(engine, normal_data):

    result = engine.predict(**normal_data)

    assert result["is_anomaly"] is False

    assert result["classification"] == "normal"

    assert result["anomaly_score"] <= engine.threshold

    assert result["anomaly_score"] == pytest.approx(
        0.3335265533404171
    )

    assert result["processing_time_ms"] > 0


# ==================================================
# PRUEBA DE ANOMALIA SINTETICA
# ==================================================

def test_anomaly_prediction(engine, normal_data):

    data = normal_data.copy()

    for variable in ("n_bytes", "n_packets", "n_flows"):

        data[variable] *= 5

    result = engine.predict(**data)

    assert result["is_anomaly"] is True

    assert result["classification"] == "anomaly"

    assert result["anomaly_score"] > engine.threshold

    assert result["anomaly_score"] == pytest.approx(
        0.6885854199888412
    )


# ==================================================
# PRUEBA DE INSTITUCION DESCONOCIDA
# ==================================================

def test_unknown_institution(engine, normal_data):

    data = normal_data.copy()

    data["institution"] = 999

    with pytest.raises(
        ValueError,
        match="Institucion desconocida"
    ):

        engine.predict(**data)


# ==================================================
# PRUEBA DE VALORES NEGATIVOS
# ==================================================

@pytest.mark.parametrize(
    "variable",
    ["n_bytes", "n_packets", "n_flows"]
)
def test_negative_values(engine, normal_data, variable):

    data = normal_data.copy()

    data[variable] = -100

    with pytest.raises(ValueError):

        engine.predict(**data)


# ==================================================
# PRUEBA DE TIMESTAMP SIN ZONA HORARIA
# ==================================================

def test_timestamp_without_timezone(engine, normal_data):

    data = normal_data.copy()

    data["timestamp"] = "2023-10-09T00:00:00"

    with pytest.raises(
        ValueError,
        match="zona horaria"
    ):

        engine.predict(**data)


# ==================================================
# PRUEBA DE INTERVALO TEMPORAL INVALIDO
# ==================================================

def test_invalid_hour(engine, normal_data):

    data = normal_data.copy()

    data["timestamp"] = "2023-10-09T00:30:00Z"

    with pytest.raises(
        ValueError,
        match="intervalo horario"
    ):

        engine.predict(**data)
