import os

from pathlib import Path

import psycopg

from dotenv import load_dotenv
from psycopg.rows import dict_row


BASE_DIR = Path(__file__).resolve().parent.parent

# Cargar configuracion del entorno local.
# Las variables existentes tienen prioridad.
load_dotenv(
    BASE_DIR / ".env",
    override=False
)


def get_connection():

    required_variables = [
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT"
    ]

    missing_variables = [
        variable
        for variable in required_variables
        if not os.getenv(variable)
    ]

    if missing_variables:

        raise RuntimeError(
            "Variables de configuracion faltantes: "
            + ", ".join(missing_variables)
        )

    connection = psycopg.connect(
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        host=os.getenv("POSTGRES_HOST"),
        port=int(os.getenv("POSTGRES_PORT")),
        connect_timeout=5,
        application_name="c05-service",
        row_factory=dict_row
    )

    return connection


def check_connection():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT
                    current_database() AS database,
                    current_user AS username,
                    current_setting(
                        'server_version'
                    ) AS server_version,
                    NOW() AS server_time
            """)

            result = cursor.fetchone()

    return result