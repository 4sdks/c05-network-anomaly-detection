
from datetime import datetime, timezone
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)

POSTGRES_INTEGER_MAX = 2147483647

POSTGRES_BIGINT_MAX = 9223372036854775807

# ==================================================
# ESQUEMA DE ENTRADA
# ==================================================

class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    institution: int = Field(
        ...,
        ge=0,
        le=POSTGRES_INTEGER_MAX,
        strict=True,
        description="Identificador de la institucion"
    )

    timestamp: datetime = Field(
        ...,
        description="Fecha y hora con zona horaria"
    )

    n_bytes: int = Field(
        ...,
        ge=0,
        le=POSTGRES_BIGINT_MAX,
        strict=True,
        description="Cantidad de bytes"
    )

    n_packets: int = Field(
        ...,
        ge=0,
        le=POSTGRES_BIGINT_MAX,
        strict=True,
        description="Cantidad de paquetes"
    )

    n_flows: int = Field(
        ...,
        ge=0,
        le=POSTGRES_BIGINT_MAX,
        strict=True,
        description="Cantidad de flujos"
    )


    # ==============================================
    # VALIDACION TEMPORAL
    # ==============================================

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp_type(cls, value):

        if not isinstance(value, (str, datetime)):

            raise ValueError(
                "El timestamp debe ser una fecha ISO 8601"
            )

        return value


    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):

            raise ValueError(
                "El timestamp debe incluir zona horaria"
            )

        value = value.astimezone(timezone.utc)

        if (
            value.minute != 0
            or value.second != 0
            or value.microsecond != 0
        ):

            raise ValueError(
                "El timestamp debe corresponder "
                "a un intervalo horario"
            )

        return value


# ==================================================
# VARIABLES NORMALIZADAS
# ==================================================

class NormalizedValues(BaseModel):

    n_bytes: float
    n_packets: float
    n_flows: float


# ==================================================
# ESQUEMA DE RESPUESTA
# ==================================================

class PredictionResponse(BaseModel):

    request_id: str

    institution: int

    timestamp: datetime

    is_anomaly: bool

    classification: Literal[
        "normal",
        "anomaly"
    ]

    anomaly_score: float

    threshold: float

    normalized_values: NormalizedValues

    model_version: str

    processing_time_ms: float

    processed_at: datetime
