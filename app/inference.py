import json
import hashlib
import math
import time

from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import joblib
import pandas as pd


# ==================================================
# CONFIGURACION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_ARTIFACT_DIR = (
    BASE_DIR / "artifacts" / "v1.0.0"
)


# ==================================================
# MOTOR DE INFERENCIA
# ==================================================

class InferenceEngine:

    def __init__(self, artifact_dir=DEFAULT_ARTIFACT_DIR):

        self.artifact_dir = Path(artifact_dir)

        self.model = None
        self.profiles = None
        self.metadata = None

        self.ready = False

        self.load_artifacts()


    # ==============================================
    # CALCULO DE SHA-256
    # ==============================================

    @staticmethod
    def calculate_sha256(file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            for block in iter(
                lambda: file.read(65536), b""
            ):
                sha256.update(block)

        return sha256.hexdigest()


    # ==============================================
    # VERIFICACION DE INTEGRIDAD
    # ==============================================

    def verify_artifact(self, file_path, expected_hash):

        calculated_hash = self.calculate_sha256(
            file_path
        )

        if calculated_hash != expected_hash:

            raise ValueError(
                f"Error de integridad: {file_path.name}"
            )


    # ==============================================
    # CARGA DE ARTEFACTOS
    # ==============================================

    def load_artifacts(self):

        metadata_path = (
            self.artifact_dir / "metadata.json"
        )

        model_path = (
            self.artifact_dir / "model.joblib"
        )

        profiles_path = (
            self.artifact_dir / "profiles.csv"
        )

        # Carga de metadatos

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        # Verificacion de integridad

        self.verify_artifact(
            model_path,
            self.metadata["artifacts"]["model"]["sha256"]
        )

        self.verify_artifact(
            profiles_path,
            self.metadata["artifacts"]["profiles"]["sha256"]
        )

        # Carga del modelo

        self.model = joblib.load(model_path)

        # Carga de perfiles historicos

        profiles = pd.read_csv(profiles_path)

        self.institutions = set(
            profiles["institution"].tolist()
        )

        self.profiles = profiles.set_index(
            ["institution", "hora_semana"]
        )

        if not self.profiles.index.is_unique:

            raise ValueError(
                "Existen perfiles historicos duplicados"
            )

        # Configuracion de inferencia

        self.features = self.metadata["features"]

        self.threshold = float(
            self.metadata["classification"]["threshold"]
        )

        self.model_version = (
            self.metadata["model_version"]
        )

        self.timezone = ZoneInfo(
            self.metadata["timezone"]
        )

        # Validacion de variables predictoras

        if (
            self.model.feature_names_in_.tolist()
            != self.features
        ):

            raise ValueError(
                "Las variables del modelo no coinciden "
                "con los metadatos"
            )

        if len(self.profiles) != (
            self.metadata["normalization"]["profiles"]
        ):

            raise ValueError(
                "Cantidad de perfiles incorrecta"
            )

        self.ready = True


    # ==============================================
    # EJECUCION DE UNA INFERENCIA
    # ==============================================

    def predict(
        self,
        institution,
        timestamp,
        n_bytes,
        n_packets,
        n_flows
    ):

        start_time = time.perf_counter()

        if not self.ready:

            raise RuntimeError(
                "El modelo no se encuentra disponible"
            )

        # Validacion de la institucion

        if institution not in self.institutions:

            raise ValueError(
                f"Institucion desconocida: {institution}"
            )

        # Validacion de las variables de trafico

        traffic_values = [
            n_bytes,
            n_packets,
            n_flows
        ]

        for value in traffic_values:

            if (
                not math.isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    "Los valores de trafico deben ser "
                    "finitos y no negativos"
                )

        # Conversion de fecha y hora

        if isinstance(timestamp, str):

            timestamp = datetime.fromisoformat(
                timestamp
            )

        if (
            timestamp.tzinfo is None
            or timestamp.utcoffset() is None
        ):

            raise ValueError(
                "El timestamp debe incluir zona horaria"
            )

        if (
            timestamp.minute != 0
            or timestamp.second != 0
            or timestamp.microsecond != 0
        ):

            raise ValueError(
                "El timestamp debe corresponder "
                "a un intervalo horario"
            )

        local_time = timestamp.astimezone(
            self.timezone
        )

        # Hora de la semana: 0 a 167

        hour_of_week = (
            local_time.weekday() * 24
            + local_time.hour
        )

        # Recuperacion del perfil historico

        profile_key = (
            institution,
            hour_of_week
        )

        if profile_key not in self.profiles.index:

            raise ValueError(
                "No existe un perfil historico "
                "para la observacion recibida"
            )

        profile = self.profiles.loc[profile_key]

        # Normalizacion de las variables

        normalized_values = {

            "n_bytes": float(
                n_bytes / profile["n_bytes_mediana"]
            ),

            "n_packets": float(
                n_packets / profile["n_packets_mediana"]
            ),

            "n_flows": float(
                n_flows / profile["n_flows_mediana"]
            )
        }

        # Preparacion de las variables predictoras

        features = pd.DataFrame([{

            "n_bytes_norm_temporal":
                normalized_values["n_bytes"],

            "n_packets_norm_temporal":
                normalized_values["n_packets"],

            "n_flows_norm_temporal":
                normalized_values["n_flows"]

        }], columns=self.features)

        # Ejecucion del modelo

        anomaly_score = float(
            -self.model.score_samples(features)[0]
        )

        # Clasificacion

        is_anomaly = (
            anomaly_score > self.threshold
        )

        classification = (
            "anomaly" if is_anomaly else "normal"
        )

        # Tiempo de procesamiento

        processing_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Resultado

        return {

            "institution": int(institution),

            "timestamp": timestamp.isoformat(),

            "is_anomaly": is_anomaly,

            "classification": classification,

            "anomaly_score": anomaly_score,

            "threshold": self.threshold,

            "normalized_values": normalized_values,

            "model_version": self.model_version,

            "processing_time_ms": processing_time_ms,

            "processed_at": datetime.now(
                timezone.utc
            ).isoformat()
        }
