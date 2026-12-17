 BEGIN;

-- ==================================================
-- MODELOS Y VERSIONES
-- ==================================================

CREATE TABLE IF NOT EXISTS models (

    model_version VARCHAR(30) PRIMARY KEY,

    model_name VARCHAR(100) NOT NULL,

    algorithm VARCHAR(100) NOT NULL,

    status VARCHAR(20) NOT NULL
        CHECK (
            status IN (
                'candidate',
                'active',
                'archived',
                'rejected'
            )
        ),

    threshold DOUBLE PRECISION NOT NULL,

    metadata JSONB NOT NULL,

    artifact_uri TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);


-- ==================================================
-- HISTORIAL DE ENTRENAMIENTOS
-- ==================================================

CREATE TABLE IF NOT EXISTS training_runs (

    training_run_id UUID PRIMARY KEY,

    model_version VARCHAR(30) NOT NULL
        REFERENCES models(model_version),

    reference_version VARCHAR(30)
        REFERENCES models(model_version),

    started_at TIMESTAMPTZ NOT NULL,

    finished_at TIMESTAMPTZ NOT NULL,

    training_time_seconds DOUBLE PRECISION NOT NULL
        CHECK (training_time_seconds >= 0),

    training_metrics JSONB NOT NULL,

    validation_metrics JSONB NOT NULL,

    test_metrics JSONB NOT NULL,

    comparison JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (finished_at >= started_at)

);


-- ==================================================
-- HISTORIAL DE SOLICITUDES
-- ==================================================

CREATE TABLE IF NOT EXISTS inference_requests (

    request_id UUID PRIMARY KEY,

    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    institution INTEGER
        CHECK (institution >= 0),

    traffic_timestamp TIMESTAMPTZ,

    input_data JSONB,

    status_code INTEGER NOT NULL
        CHECK (status_code BETWEEN 100 AND 599),

    processing_time_ms DOUBLE PRECISION NOT NULL
        CHECK (processing_time_ms >= 0),

    resource_metrics JSONB,

    error_message TEXT

);


-- ==================================================
-- RESULTADOS DE PREDICCIONES
-- ==================================================

CREATE TABLE IF NOT EXISTS predictions (

    prediction_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    request_id UUID NOT NULL
        REFERENCES inference_requests(request_id),

    model_version VARCHAR(30) NOT NULL
        REFERENCES models(model_version),

    institution INTEGER NOT NULL
        CHECK (institution >= 0),

    traffic_timestamp TIMESTAMPTZ NOT NULL,

    n_bytes BIGINT NOT NULL
        CHECK (n_bytes >= 0),

    n_packets BIGINT NOT NULL
        CHECK (n_packets >= 0),

    n_flows BIGINT NOT NULL
        CHECK (n_flows >= 0),

    is_anomaly BOOLEAN NOT NULL,

    anomaly_score DOUBLE PRECISION NOT NULL,

    threshold DOUBLE PRECISION NOT NULL,

    normalized_values JSONB NOT NULL,

    inference_time_ms DOUBLE PRECISION NOT NULL
        CHECK (inference_time_ms >= 0),

    processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (is_anomaly = (anomaly_score > threshold))

);


-- ==================================================
-- INDICES
-- ==================================================

CREATE INDEX IF NOT EXISTS idx_models_status
    ON models(status);

CREATE INDEX IF NOT EXISTS idx_training_model
    ON training_runs(model_version);

CREATE INDEX IF NOT EXISTS idx_requests_received
    ON inference_requests(received_at);

CREATE INDEX IF NOT EXISTS idx_requests_status
    ON inference_requests(status_code);

CREATE INDEX IF NOT EXISTS idx_predictions_request
    ON predictions(request_id);

CREATE INDEX IF NOT EXISTS idx_predictions_model
    ON predictions(model_version);

CREATE INDEX IF NOT EXISTS idx_predictions_institution_time
    ON predictions(institution, traffic_timestamp);

CREATE INDEX IF NOT EXISTS idx_predictions_anomaly_time
    ON predictions(is_anomaly, processed_at);

COMMIT;