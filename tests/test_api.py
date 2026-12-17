
import pytest

import psycopg

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

from app.metrics import MODEL_PREDICTIONS


# ==================================================
# CONFIGURACION DEL ENTORNO DE PRUEBAS
# ==================================================

@pytest.fixture(autouse=True)
def mock_database():

    with (
        patch(
            "app.main.check_connection",
            return_value={"database": "test"}
        ) as mock_connection,

        patch(
            "app.main.save_prediction",
            return_value=True
        ) as mock_prediction,

        patch(
            "app.main.save_failed_request",
            return_value=True
        ) as mock_failed_request
    ):

        yield {
            "connection": mock_connection,
            "prediction": mock_prediction,
            "failed_request": mock_failed_request
        }

@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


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
# PRUEBA DEL ENDPOINT HEALTHZ
# ==================================================

def test_healthz(client):

    response = client.get("/healthz")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


# ==================================================
# PRUEBA DEL ENDPOINT READYZ
# ==================================================

def test_readyz(client):

    response = client.get("/readyz")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ready"

    assert data["model_version"] == "v1.0.0"

    assert data["institutions"] == 30

    assert data["profiles"] == 5040
    
    assert data["database"] == "available"


# ==================================================
# PRUEBA DEL ENDPOINT MODEL INFO
# ==================================================

def test_model_info(client):

    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "C05"

    assert data["model_version"] == "v1.0.0"

    assert data["algorithm"] == "IsolationForest"


# ==================================================
# PRUEBA DE PREDICCION NORMAL
# ==================================================

def test_predict_normal(client, normal_data):

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 200

    data = response.json()

    assert data["classification"] == "normal"

    assert data["is_anomaly"] is False

    assert data["request_id"]

    assert data["model_version"] == "v1.0.0"

    assert data["anomaly_score"] == pytest.approx(
        0.3335265533404171
    )


# ==================================================
# PRUEBA DE PREDICCION ANOMALA
# ==================================================

def test_predict_anomaly(client, normal_data):

    data = normal_data.copy()

    for variable in ("n_bytes", "n_packets", "n_flows"):

        data[variable] *= 5

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 200

    result = response.json()

    assert result["classification"] == "anomaly"

    assert result["is_anomaly"] is True

    assert result["anomaly_score"] == pytest.approx(
        0.6885854199888412
    )


# ==================================================
# PRUEBA DE INSTITUCION DESCONOCIDA
# ==================================================

def test_unknown_institution(client, normal_data):

    data = normal_data.copy()

    data["institution"] = 999

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422

    assert "Institucion desconocida" in response.json()["detail"]


# ==================================================
# PRUEBA DE VALORES NEGATIVOS
# ==================================================

@pytest.mark.parametrize(
    "variable",
    ["n_bytes", "n_packets", "n_flows"]
)
def test_negative_values(client, normal_data, variable):

    data = normal_data.copy()

    data[variable] = -100

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


# ==================================================
# PRUEBA DE TIMESTAMP SIN ZONA HORARIA
# ==================================================

def test_timestamp_without_timezone(client, normal_data):

    data = normal_data.copy()

    data["timestamp"] = "2023-10-09T00:00:00"

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


# ==================================================
# PRUEBA DE INTERVALO TEMPORAL INVALIDO
# ==================================================

def test_invalid_hour(client, normal_data):

    data = normal_data.copy()

    data["timestamp"] = "2023-10-09T00:30:00Z"

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422


# ==================================================
# PRUEBA DEL ENDPOINT METRICS
# ==================================================

def test_metrics(client):

    response = client.get("/metrics")

    assert response.status_code == 200

    assert "model_loaded 1.0" in response.text

    assert "model_predictions_total" in response.text

    assert "http_requests_total" in response.text

    assert "model_inference_duration_seconds" in response.text

    assert "model_anomaly_score" in response.text


# ==================================================
# PRUEBA DE INCREMENTO DEL CONTADOR
# ==================================================

def test_prediction_counter(client, normal_data):

    counter = MODEL_PREDICTIONS.labels(
        model_version="v1.0.0",
        classification="normal"
    )

    before = counter._value.get()

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 200

    after = counter._value.get()

    assert after == before + 1


# ==================================================
# PRUEBA DE SOLICITUD INVALIDA Y CONTADORES
# ==================================================

def test_invalid_request_counter(client, normal_data):

    normal_counter = MODEL_PREDICTIONS.labels(
        model_version="v1.0.0",
        classification="normal"
    )

    anomaly_counter = MODEL_PREDICTIONS.labels(
        model_version="v1.0.0",
        classification="anomaly"
    )

    normal_before = normal_counter._value.get()

    anomaly_before = anomaly_counter._value.get()

    data = normal_data.copy()

    data["institution"] = 999

    response = client.post(
        "/predict",
        json=data
    )

    assert response.status_code == 422

    assert normal_counter._value.get() == normal_before

    assert anomaly_counter._value.get() == anomaly_before


# ==================================================
# PRUEBA DE DOCUMENTACION OPENAPI
# ==================================================

def test_docs(client):

    response = client.get("/docs")

    assert response.status_code == 200

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert "/predict" in response.json()["paths"]
    

# ==================================================
# PRUEBA DE PERSISTENCIA EXITOSA
# ==================================================

def test_prediction_persistence(
    client,
    normal_data,
    mock_database
):

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 200

    mock_database["prediction"].assert_called_once()

    mock_database["failed_request"].assert_not_called()

    arguments = (
        mock_database["prediction"].call_args.kwargs
    )

    assert arguments["request_id"] == (
        response.json()["request_id"]
    )

    assert arguments["data"].institution == 0

    assert arguments["result"]["model_version"] == "v1.0.0"

    assert arguments["result"]["is_anomaly"] is False


# ==================================================
# PRUEBA DE PERSISTENCIA DE INSTITUCION DESCONOCIDA
# ==================================================

def test_unknown_institution_persistence(
    client,
    normal_data,
    mock_database
):

    normal_data["institution"] = 999

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 422

    mock_database["prediction"].assert_not_called()

    mock_database["failed_request"].assert_called_once()

    arguments = (
        mock_database["failed_request"].call_args.kwargs
    )

    assert arguments["status_code"] == 422

    assert arguments["institution"] == 999


# ==================================================
# PRUEBA DE PERSISTENCIA DE DATOS INVALIDOS
# ==================================================

def test_invalid_data_persistence(
    client,
    normal_data,
    mock_database
):

    normal_data["n_bytes"] = -100

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 422

    mock_database["prediction"].assert_not_called()

    mock_database["failed_request"].assert_called_once()

    arguments = (
        mock_database["failed_request"].call_args.kwargs
    )

    assert arguments["status_code"] == 422


# ==================================================
# PRUEBA DE POSTGRESQL NO DISPONIBLE
# ==================================================

def test_database_unavailable(
    client,
    normal_data,
    mock_database
):

    mock_database["prediction"].side_effect = (
        psycopg.OperationalError(
            "Conexion no disponible"
        )
    )

    counter = MODEL_PREDICTIONS.labels(
        model_version="v1.0.0",
        classification="normal"
    )

    before = counter._value.get()

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Servicio de persistencia no disponible"
    )

    assert counter._value.get() == before


# ==================================================
# PRUEBA DE READYZ SIN POSTGRESQL
# ==================================================

def test_readyz_database_unavailable(
    client,
    mock_database
):

    mock_database["connection"].side_effect = (
        psycopg.OperationalError(
            "Conexion no disponible"
        )
    )

    response = client.get("/readyz")

    assert response.status_code == 503

    response = client.get("/healthz")

    assert response.status_code == 200


# ==================================================
# PRUEBA DE ERROR INTERNO DE PERSISTENCIA
# ==================================================

def test_internal_persistence_error(
    client,
    normal_data,
    mock_database
):

    mock_database["prediction"].side_effect = (
        RuntimeError("Error de almacenamiento")
    )

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Error de persistencia"
    )


# ==================================================
# PRUEBA DE LIMITES NUMERICOS DE POSTGRESQL
# ==================================================

@pytest.mark.parametrize(
    "variable,value",
    [
        ("institution", 2147483648),
        ("n_bytes", 9223372036854775808),
        ("n_packets", 9223372036854775808),
        ("n_flows", 9223372036854775808)
    ]
)
def test_postgresql_numeric_limits(
    client,
    normal_data,
    mock_database,
    variable,
    value
):

    normal_data[variable] = value

    response = client.post(
        "/predict",
        json=normal_data
    )

    assert response.status_code == 422

    mock_database["prediction"].assert_not_called()

    mock_database["failed_request"].assert_called_once()
