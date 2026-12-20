# C05 — Detección de anomalías en el tráfico de redes de telecomunicaciones

Trabajo Final Integrador — Infraestructura Tecnológica para Inteligencia Artificial, UNLu, 2026. Autor: José María Castellón. Trabajo individual.

Repositorio basado en el [template de la cátedra](https://github.com/dpetrocelli/infra-cloud-template). Los componentes de ejemplo heredados no forman parte del servicio C05.

## 1. Objetivo y modelo

Detectar comportamientos estadísticamente inusuales en tráfico horario mediante Isolation Forest. Se utiliza CESNET-TimeSeries24, nivel instituciones, con flujos, paquetes y bytes. El conjunto original comprende 283 instituciones y aproximadamente 40 semanas; la PoC selecciona 30 instituciones de distintos niveles de tráfico. No existen etiquetas operativas de anomalías: se evalúan eventos sintéticos y se compara con una línea base estadística.

El modelo C05 utiliza normalización por institución y hora de la semana (zona Europe/Prague), 100 árboles, max_samples=256, random_state=42 y un umbral calibrado con contaminación del 5 %. El artefacto activo v1.0.0 incluye model.joblib, profiles.csv y metadata.json. Umbral: 0.5499799204092015. En prueba sintética: F1=0.3000, tasa aparente de falsos positivos=4.38 %, 100/120 eventos detectados y demora media de 2.08 horas. No son métricas de incidentes reales etiquetados.

## 2. Arquitectura

```mermaid
flowchart LR
 D[Dataset] --> T[Entrenamiento Docker local]
 T --> A[Artefactos versionados]
 A -->|Transferencia manual| G[Cloud Storage]
 A -->|Versión activa incluida en imagen| I[FastAPI en GKE]
 C[Cliente] --> I
 I --> P[PostgreSQL StatefulSet + PVC]
 T -->|Registro y recuperación| P
 I --> M[Prometheus]
 M --> F[Grafana]
 M --> L[Alertmanager]
 R[GitHub Actions OIDC] --> AR[Artifact Registry]
 AR --> I
 TF[Terraform] --> GKE[GKE y red]
 GKE --> I
```

La API es stateless; PostgreSQL conserva solicitudes, predicciones, modelos y entrenamientos. Los perfiles históricos se distribuyen junto al modelo. El entrenamiento se ejecutó localmente; la carga a GCS y recuperación del registro en GKE fueron manuales. No existe promoción automática ni descarga dinámica del modelo desde GCS.

## 3. Organización

| Ruta | Contenido |
|---|---|
| app/ | API, inferencia, esquemas y métricas |
| database/ | Esquema y acceso a PostgreSQL |
| training/ | Entrenamiento, evaluación, versionado y recuperación |
| artifacts/v1.0.0/ | Artefacto activo incluido en Git |
| scripts/ | PoC, validaciones y pruebas de carga |
| tests/ | Pruebas automatizadas |
| Dockerfile.inference, Dockerfile.training, Dockerfile.test | Imágenes propias |
| docker-compose.yml | Entorno local |
| terraform/envs/dev/ | Infraestructura GCP |
| helm/charts/c05-inference/ | Despliegue de inferencia y HPA |
| kubernetes/ | PostgreSQL, RBAC y monitoreo |
| .github/workflows/c05-ci-cd.yml | Pipeline propio |

## 4. Requisitos

Entorno utilizado: Windows 11, CMD, Docker Desktop con WSL2, Python 3.14.11, Git, Terraform 1.16.6, Helm 4.3.3, kubectl y Google Cloud CLI. Los comandos siguientes están orientados a CMD. Para la ejecución local no se requiere cuenta GCP ni dataset.

```cmd
git clone https://github.com/4sdks/c05-network-anomaly-detection.git
cd c05-network-anomaly-detection
copy .env.example .env
notepad .env
```

Reemplazar CHANGE_ME por una contraseña propia. Mantener .env fuera de Git. Comprobar que los puertos locales 8080 y POSTGRES_PORT estén libres y que no existan contenedores c05-postgres/c05-inference ni el volumen c05-postgres-data de otra instalación. Compose fija esos nombres: cambiar de directorio no garantiza aislamiento. No borrar recursos ajenos; detener o aislar la instalación anterior antes de probar un clon.

## 5. Ejecución local

```cmd
docker compose up -d postgres
docker compose ps
```

Esperar a que PostgreSQL esté healthy. Inicializar una base nueva (no ejecutar sobre una base existente sin revisar el esquema):

```cmd
docker exec -i c05-postgres psql -v ON_ERROR_STOP=1 -U anomaly_user -d anomaly_detection < database\schema.sql
docker compose up -d --build inference
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/readyz
```

Los ejemplos usan usuario y base de .env.example; adaptar si se modifican. Antes de predecir, registrar el modelo activo en la base. Con Python local y las dependencias comunes instaladas (ver sección 7), y con .env apuntando al puerto local de PostgreSQL:

```cmd
python -c "from database.model_repository import register_model; register_model('v1.0.0','active')"
```

Consultar http://127.0.0.1:8080/docs para la interfaz OpenAPI. Para detener conservando datos: `docker compose down`. No usar `down -v` salvo que se quiera eliminar deliberadamente el volumen de la instalación.

## 6. API

| Método | Endpoint | Función |
|---|---|---|
| GET | /healthz | Salud del proceso |
| GET | /readyz | Modelo cargado y conectividad a la base |
| GET | /model/info | Información del modelo |
| GET | /metrics | Métricas Prometheus |
| POST | /predict | Predicción de un punto horario |

Ejemplo CMD:

```cmd
curl -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d "{\"institution\":0,\"timestamp\":\"2023-10-09T00:00:00Z\",\"n_bytes\":22650855016,\"n_packets\":24425836,\"n_flows\":493287}"
```

La respuesta incluye institución, timestamp, clasificación, is_anomaly, anomaly_score, threshold, normalized_values, model_version, processing_time_ms y processed_at. Para el ejemplo normal se observó score aproximado 0.33353 y is_anomaly=false. Los tiempos varían. Se requieren instituciones conocidas, timestamp con zona horaria alineado a la hora y cantidades enteras no negativas. Entradas inválidas: HTTP 422; indisponibilidad de base: HTTP 503 cuando se detecta como error de conexión; errores internos: HTTP 500.

## 7. Reproducción experimental

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-common.txt -r requirements-inference.txt -r requirements-test.txt
```

Obtener CESNET-TimeSeries24 desde su publicación original (buscar por el nombre del dataset en Zenodo). Respetar su licencia. Extraer los datos con esta estructura, sin incorporar los CSV a Git:

```text
dataset/
  institutions/agg_1_hour/*.csv
  times/times_1_hour.csv
  weekends_and_holidays.csv
```

Crear los directorios resultados y modelos si no existen. Ejecutar los scripts desde la raíz, en orden, comprobando la salida de cada uno:

| Scripts | Etapa |
|---|---|
| 01–03 | Exploración, selección y preparación de PoC |
| 04–05 | Línea base estadística |
| 06–08 | Modelos A, B y C |
| 09–11 | Anomalías sintéticas de validación, comparación y optimización |
| 12–13 | Anomalías sintéticas de prueba y evaluación final |
| 14 | Generación de metadata y artefacto inicial |
| 15–18 | Validaciones del servicio, rollback y recuperación (requieren entorno preparado) |

Ejemplo: `python scripts\01_exploracion.py`. No ejecutar indiscriminadamente los scripts de validación o generación de artefactos sobre una instalación con datos importantes. El script 14 puede afectar el artefacto inicial; conservar la versión Git original y usar un entorno experimental separado. Los scripts originales se incorporaron al repositorio conservando su ubicación relativa. La ejecución secuencial completa desde un clon nuevo queda pendiente de comprobación.

## 8. Entrenamiento y versionado

Con PostgreSQL inicializado, modelo de referencia registrado y resultados de la PoC disponibles (dataset_poc.csv, dataset_sintetico.csv, dataset_sintetico_prueba.csv y archivos de evaluación de referencia):

```cmd
docker compose --profile training build training
docker compose run --rm --no-deps training --version v1.4.0 --reference-version v1.0.0
```

Elegir una versión nueva si ya existe v1.4.0. El entrenamiento genera artefactos, metadata, hashes SHA-256, métricas y comparación con la referencia. Registra el ciclo en PostgreSQL; una versión aceptada queda como candidate, no se activa automáticamente. La recuperación mediante `training.recovery.recover_training(version)` permite registrar un artefacto válido tras una interrupción sin reentrenar. El ciclo v1.4.0 validado tardó aproximadamente 0.448 s en el ajuste del modelo; no incluye toda la ejecución ni el arranque del contenedor.

## 9. Pruebas automatizadas

```cmd
docker build -f Dockerfile.inference -t c05-inference:v1.0.0 .
docker build -f Dockerfile.training -t c05-training:v1.0.0 .
docker build -f Dockerfile.test -t c05-test:v1.0.0 .
docker run --rm --network none c05-test:v1.0.0
```

Resultado observado durante el desarrollo: 59 pruebas aprobadas. Validación adicional:

```cmd
helm lint helm/charts/c05-inference
helm template c05-inference helm/charts/c05-inference --namespace c05
cd terraform\envs\dev
terraform init -backend=false
terraform validate
cd ..\..\..
```

Realizar la validación offline en un clon sin backend inicializado, no sobre un entorno Terraform activo.

## 10. Despliegue en GCP

**Estado de entrega:** el clúster, registro de imágenes, bucket de artefactos y recursos propios de CI fueron eliminados tras las pruebas. No ejecutar el pipeline completo hasta reprovisionarlos. El despliegue genera costos. Configurar previamente facturación, permisos y alerta de presupuesto (en el proyecto original: USD 10, alertas al 50/90/100 %; no es un límite de gasto).

Arquitectura probada: GKE Standard zonal us-central1-a, dos nodos e2-standard-2, discos de arranque de 30 GB, Artifact Registry regional, VPC propia, GCS y PostgreSQL con PVC de 1 GiB. El servicio usa ClusterIP y HPA de 1 a 5 réplicas al 70 % de CPU solicitada.

### 10.1 Infraestructura

Configurar un proyecto propio, habilitar APIs necesarias (Compute, Kubernetes Engine, Artifact Registry, IAM, IAM Credentials, STS y Storage), autenticar gcloud y ADC. Crear previamente un bucket privado y versionado para el estado remoto. Usar nombres globalmente únicos.

```cmd
set PROJECT_ID=mi-proyecto-gcp
set REGION=us-central1
set ZONE=us-central1-a
gcloud config set project %PROJECT_ID%
gcloud auth login
gcloud auth application-default login
cd terraform\envs\dev
copy dev.tfvars.example dev.tfvars
notepad dev.tfvars
notepad backend.hcl
```

En dev.tfvars indicar el project_id propio. En backend.hcl indicar `bucket = "NOMBRE_BUCKET_ESTADO"`. El prefijo remoto está definido en backend.tf. Si el directorio se usó para validación offline, reinicializar el backend.

```cmd
terraform init -reconfigure -backend-config=backend.hcl
terraform plan -var-file=dev.tfvars -var="enable_gke=true" -out=deploy.tfplan
terraform apply deploy.tfplan
terraform output
cd ..\..\..
gcloud container clusters get-credentials c05-dev-gke --zone %ZONE% --project %PROJECT_ID%
```

El bucket de modelos se denomina PROJECT_ID-c05-artifacts. No confundirlo con el bucket de estado.

### 10.2 Publicación inicial

```cmd
set AR=%REGION%-docker.pkg.dev/%PROJECT_ID%/c05-models
gcloud auth configure-docker %REGION%-docker.pkg.dev
docker build -f Dockerfile.inference -t %AR%/c05-inference:v1.0.0 .
docker build -f Dockerfile.training -t %AR%/c05-training:v1.0.0 .
docker push %AR%/c05-inference:v1.0.0
docker push %AR%/c05-training:v1.0.0
gcloud storage cp artifacts/v1.0.0/* gs://%PROJECT_ID%-c05-artifacts/artifacts/v1.0.0/
```

### 10.3 PostgreSQL e inferencia

```cmd
kubectl apply -f kubernetes/namespace.yaml
copy kubernetes\postgres\.env.example kubernetes\postgres\.env
notepad kubernetes\postgres\.env
kubectl create secret generic c05-postgres-secret -n c05 --from-env-file=kubernetes/postgres/.env
kubectl create configmap c05-postgres-schema -n c05 --from-file=schema.sql=database/schema.sql
kubectl apply -f kubernetes/postgres/service.yaml
kubectl apply -f kubernetes/postgres/statefulset.yaml
kubectl rollout status statefulset/c05-postgres -n c05
helm upgrade --install c05-inference helm/charts/c05-inference -n c05 --set image.repository=%AR%/c05-inference --set-string image.tag=v1.0.0 --wait --timeout 5m
```

Verificar que el nombre del ConfigMap y las claves coincidan con statefulset.yaml antes de aplicar. Registrar v1.0.0 en PostgreSQL antes de enviar predicciones: utilizar port-forward al servicio c05-postgres (por ejemplo 15432:5432), configurar las variables POSTGRES_* del proceso local con las credenciales del Secret y ejecutar register_model como en la sección 5, indicando artifact_uri con la URI GCS correspondiente. No publicar ni imprimir la contraseña. Comprobar las tablas y el registro activo.

```cmd
kubectl get pods,svc,pvc,hpa -n c05
kubectl port-forward -n c05 svc/c05-inference 8080:8080
```

Desde otra terminal probar los endpoints de la sección 6.

## 11. CI/CD

El workflow propio c05-ci-cd.yml ejecuta test, publish y deploy. Las PR a main ejecutan validaciones; push a main y ejecución manual sobre main pueden publicar y desplegar. Las imágenes se etiquetan con SHA del commit. Terraform se valida en CI, pero el apply se ejecuta localmente.

Configurar Workload Identity Federation con emisor https://token.actions.githubusercontent.com, mapeo google.subject=assertion.sub y attribute.repository=assertion.repository, condición restringida al repositorio propio y refs/heads/main. Crear dos cuentas de servicio: writer con roles/artifactregistry.writer sobre el repositorio AR, deployer con roles/container.clusterViewer en el proyecto. Otorgar roles/iam.workloadIdentityUser sobre cada cuenta al principalSet del repositorio autorizado. Adaptar el sujeto de kubernetes/ci-rbac.yaml al correo de la cuenta deployer y aplicar el manifiesto en c05. No usar claves JSON.

Variables de GitHub Actions:

| Variable | Valor de referencia |
|---|---|
| GCP_PROJECT_ID | Proyecto propio |
| GCP_REGION | us-central1 |
| GCP_ZONE | us-central1-a |
| AR_REPOSITORY | c05-models |
| GKE_CLUSTER | c05-dev-gke |
| GKE_NAMESPACE | c05 |
| WIF_PROVIDER | Nombre completo del proveedor WIF |
| CI_WRITER_SA | Correo de la cuenta writer |
| CI_DEPLOYER_SA | Correo de la cuenta deployer |

Las identidades originales fueron eliminadas. Recrearlas y actualizar las variables antes de habilitar el pipeline. Revisar también los workflows heredados del template y deshabilitar los que no correspondan. Para commits de documentación mientras la infraestructura esté eliminada, usar `[skip ci]` (evita los disparadores push/PR compatibles; no impide una ejecución manual).

## 12. Observabilidad

```cmd
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm upgrade --install c05-monitoring prometheus-community/kube-prometheus-stack --version 96.9.0 -n monitoring --create-namespace -f kubernetes/monitoring/values.yaml --wait --timeout 10m
kubectl apply -f kubernetes/monitoring/servicemonitor.yaml
kubectl apply -f kubernetes/monitoring/prometheusrule.yaml
```

Importar kubernetes/monitoring/c05-dashboard.json en Grafana, seleccionando la fuente Prometheus. Acceder mediante port-forward a los servicios del namespace monitoring; consultar nombres con `kubectl get svc -n monitoring`. El dashboard muestra carga del modelo, solicitudes, anomalías, latencia y throughput. C05HighAnomalyRate alerta cuando la fracción de anomalías supera 15 % en una hora, con al menos 20 predicciones y persistencia de 10 minutos. Se verificaron estados pending y firing y recepción en Alertmanager, sin notificación externa. No equivale a una prueba de degradación real.

## 13. Rendimiento

Pruebas internas al clúster, 30 segundos por escenario, sin errores HTTP ni de transporte. Latencia media y P95 en ms; throughput en solicitudes/s.

| Réplicas | Concurrencia | Solicitudes | Throughput | Media | P95 |
|---:|---:|---:|---:|---:|---:|
|1|1|413|13.76|72.45|107.95|
|1|2|476|15.80|126.11|188.31|
|1|5|465|15.41|322.60|473.86|
|1|10|431|14.08|704.50|1256.61|
|3|1|395|13.14|75.78|114.87|
|3|2|465|15.46|128.65|219.42|
|3|5|460|15.21|325.68|583.46|
|3|10|659|21.79|454.31|823.28|
|5|1|431|14.36|69.40|98.43|
|5|2|617|20.54|96.93|148.77|
|5|5|660|21.86|226.88|396.04|
|5|10|628|20.78|476.31|947.21|

Total: 6100 solicitudes con réplicas fijas. Con HPA habilitado, concurrencia 20 y duración 180 s: 3250 solicitudes, 17.99 solicitudes/s, media 1098.76 ms, P95 2041.24 ms, cero errores; escalado observado de 1 a 5 y retorno a 1. Total experimental: 9350 solicitudes. El escalado no fue lineal; no se aisló la causa del límite de rendimiento. Una lectura horaria de las 283 instituciones equivale a 0.079 solicitudes/s en promedio, aunque las llegadas pueden concentrarse en ráfagas.

Reproducción de la carga (requiere GKE activo):

```cmd
kubectl run c05-load-test -n c05 --image=python:3.14.11-slim --restart=Never --command -- sleep 7200
kubectl wait --for=condition=Ready pod/c05-load-test -n c05 --timeout=120s
kubectl cp scripts/load_test.py c05/c05-load-test:/tmp/load_test.py
helm upgrade c05-inference helm/charts/c05-inference -n c05 --reuse-values --set autoscaling.enabled=false --set replicaCount=1 --wait --timeout 5m
kubectl exec -n c05 c05-load-test -- python /tmp/load_test.py --replicas 1 --concurrency 1 --duration 30
```

Repetir con concurrencia 2, 5 y 10 y luego con replicaCount=3 y 5 (esperar rollout). El argumento --replicas solo etiqueta el resultado. Restaurar HPA con `helm upgrade c05-inference helm/charts/c05-inference -n c05 --reuse-values --set autoscaling.enabled=true --wait --timeout 5m`, ejecutar carga con --replicas 1 --concurrency 20 --duration 180 y observar `kubectl get hpa -n c05 -w` en otra terminal. Eliminar el pod de carga al terminar.

## 14. Respaldo y limpieza

Antes de eliminar recursos, respaldar PostgreSQL y verificar el catálogo del respaldo. Conservar artefactos y resultados fuera de Git. Ejemplo CMD:

```cmd
kubectl exec -n c05 c05-postgres-0 -- pg_dump -U anomaly_user -d anomaly_detection -Fc > c05-backup.dump
kubectl exec -i -n c05 c05-postgres-0 -- pg_restore --list < c05-backup.dump
```

No subir el dump al repositorio. La verificación de catálogo no sustituye una restauración completa. Eliminar releases, cargas y PVC propios solo después de respaldar; el PVC tiene política Delete. Si el uninstall de monitoreo se bloquea por finalizers, inspeccionar los recursos y el operador antes de intervenir. Vaciar las generaciones de objetos del bucket de artefactos propio solo después de verificar las copias. Revisar el plan de destrucción antes de aprobarlo:

```cmd
cd terraform\envs\dev
terraform plan -destroy -var-file=dev.tfvars -var="enable_gke=true" -out=destroy.tfplan
terraform apply destroy.tfplan
terraform state list
```

Verificar clústeres, instancias, discos, direcciones, Artifact Registry y buckets; eliminar identidades y bindings de CI exclusivos del proyecto. Conservar el bucket de estado compartido. Considerar retención por soft delete y demora de facturación. El 20/12/2026 se observaron USD 8.64 de costo bruto y USD 8.64 de descuentos, neto USD 0; no garantiza ausencia de cargos posteriores.

## 15. Limitaciones

Anomalía estadística no equivale a congestión, corte o ataque. Datos faltantes no son tráfico cero. La resolución horaria oculta eventos breves; feriados y cambios de hábitos pueden producir alertas. La evaluación sintética no sustituye etiquetas reales. Se requiere validación humana, gestión de deriva, política de reentrenamiento, control de acceso, TLS, respaldo/restauración comprobada, monitoreo de disponibilidad de datos y automatización de promoción antes de producción real. La PoC no implementó k3s; se usó Compose local y GKE en nube. No se garantiza reproducibilidad bit a bit de dependencias transitivas ni de tiempos de ejecución.

## 16. Referencias

- CESNET-TimeSeries24, dataset público de tráfico de red (consultar publicación y licencia originales).
- Liu, Ting y Zhou, Isolation Forest (2008), DOI: 10.1109/ICDM.2008.17.
- [Scikit-learn](https://scikit-learn.org/), [FastAPI](https://fastapi.tiangolo.com/), [PostgreSQL](https://www.postgresql.org/docs/), [Terraform](https://developer.hashicorp.com/terraform/docs), [GKE](https://cloud.google.com/kubernetes-engine/docs), [Prometheus](https://prometheus.io/docs/), [Grafana](https://grafana.com/docs/).
- [Template de la cátedra](https://github.com/dpetrocelli/infra-cloud-template).

Los resultados indicados corresponden a las pruebas realizadas durante el TFI.

Validación adicional de reproducibilidad

El 20 de diciembre de 2026 se realizó una validación independiente a partir de un clon limpio del repositorio público, correspondiente al commit 61d5831.

Para evitar interferencias con el entorno original, se utilizaron archivos complementarios de configuración de Docker Compose y del Dockerfile de pruebas, sin modificar el código fuente, los artefactos del modelo ni las pruebas automatizadas.

| Componente evaluado | Resultado |
|---|---|
| Clonación y verificación del repositorio | Correcto |
| Reconstrucción de la imagen de inferencia | Correcto |
| Creación independiente de PostgreSQL | Correcto |
| Inicialización del esquema SQL | 4 tablas y 8 índices explícitos |
| Registro del modelo v1.0.0 | Correcto |
| Endpoints `/healthz` y `/readyz` | Operativos |
| Predicción de tráfico normal | Score: 0.3335265533404171 |
| Predicción de tráfico anómalo | Score: 0.6885854199888412 |
| Persistencia de predicciones | Correcto |
| Exposición de métricas | Correcto |
| Reconstrucción de la imagen de entrenamiento | Correcto |
| Pruebas automatizadas sin acceso a la red | 59 de 59 aprobadas en 3,45 segundos |

Los puntajes de anomalía obtenidos coincidieron exactamente con los registrados durante las pruebas originales para los mismos casos de entrada.

La validación confirma la reproducibilidad local del servicio de inferencia, la persistencia de resultados, la instrumentación de métricas, la construcción del servicio de entrenamiento y la ejecución de las pruebas automatizadas.

No se repitió el ciclo completo de entrenamiento, la ejecución secuencial de los scripts experimentales ni el aprovisionamiento de infraestructura en Google Cloud. Los comandos de reprovisionamiento en una cuenta GCP diferente constituyen una guía de adaptación y no una ejecución adicional comprobada.

Finalizada la validación, se eliminaron los contenedores y la red del entorno independiente, conservando el volumen de PostgreSQL con los resultados obtenidos.
