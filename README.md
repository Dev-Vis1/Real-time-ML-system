# Real-time ML System

Production-oriented foundation for a real-time fraud detection platform with:
- synthetic transaction generation (Spark)
- reproducible data workflow orchestration (DVC)
- model tracking and registry (MLflow)
- observability stack (Prometheus + Grafana)
- planned online serving path (FastAPI + Redis)

## Architecture diagram

```mermaid
flowchart LR
	A[Raw Transactions\nSpark Generator] --> B[Offline Features\nParquet + DVC]
	B --> C[Training Pipeline]
	C --> D[MLflow Registry\nProduction Stage]
	B --> E[Redis Online Features]
	D --> F[FastAPI Inference API]
	E --> F
	F --> G[Prediction Clients]
	F --> H[Prometheus Metrics]
	H --> I[Grafana Dashboards]
```

The current repository has the data generator and observability stack in place, while training and serving components shown above are the intended production target.

## Repository layout

- `configs/` - feature, model, and monitoring configs
- `data/` - raw, processed, and feature datasets
- `docker/` - container provisioning assets
- `pipelines/` - orchestration code (planned)
- `src/` - data, training, serving, and monitoring modules
- `tests/` - automated tests (planned)
- `dvc.yaml` - stage graph for reproducible pipeline execution
- `docker-compose.yml` - local platform stack

## Current implementation status

Implemented now:
- `src/data_pipeline/generate_data.py` synthetic data generation
- MLflow/Postgres/Redis/Prometheus/Grafana services in `docker-compose.yml`
- Prometheus scrape config and Grafana datasource provisioning

Planned but not yet implemented in this repo:
- `src/data_pipeline/build_features.py`
- `src/data_pipeline/validate_data.py`
- `src/data_pipeline/push_to_redis.py`
- `src/training/train.py`
- serving app and `docker/api.Dockerfile`
- test suite under `tests/`

The DVC and Docker Compose files already reference some of these planned components.

## Prerequisites

- Python 3.13
- Java 21 (for Spark local runtime compatibility in current script)
- Docker Desktop with Compose v2
- Git

## Local setup

### 1. Create environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install dependencies (minimum to run current data pipeline)

```powershell
pip install -r requirements/data.txt
```

Optional role-specific installs:

```powershell
pip install -r requirements/training.txt
pip install -r requirements/serving.txt
pip install -r requirements/monitoring.txt
```

### 3. Generate synthetic raw data

```powershell
python src/data_pipeline/generate_data.py
```

Output:
- `data/raw/transactions.parquet`

## Local platform services

Start core platform services:

```powershell
docker compose up -d postgres mlflow redis prometheus grafana
```

Endpoints:
- MLflow: http://localhost:5000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin/admin)

Stop services:

```powershell
docker compose down
```

Remove services and volumes:

```powershell
docker compose down -v
```

## DVC pipeline notes

`dvc.yaml` defines a complete pipeline, but only `generate_raw_data` is currently executable with existing source files.

Safe command now:

```powershell
dvc repro generate_raw_data
```

Running all stages will fail until planned scripts are added.

## Production documentation

- [Production Deployment Guide](docs/PRODUCTION_DEPLOYMENT.md)
- [Production Operations Runbook](docs/PRODUCTION_RUNBOOK.md)
- [Production Environment Template](configs/.env.production.template)

## Recommended next implementation milestones

1. Add serving implementation and `docker/api.Dockerfile`.
2. Implement missing DVC stages referenced in `dvc.yaml`.
3. Add automated tests under `tests/` and CI checks.
4. Add secrets management and non-default credentials for production.
