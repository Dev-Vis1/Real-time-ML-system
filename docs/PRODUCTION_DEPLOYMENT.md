# Production Deployment Guide

This document defines the production deployment baseline for the Real-time ML System.

## 1. Target production architecture

Core services:
- API service (FastAPI) for online inference
- Redis for online feature retrieval
- MLflow tracking and model registry
- Postgres as MLflow backend store
- Prometheus for metrics scraping
- Grafana for dashboards and alert visualization

Data and model flow:
1. Data pipeline generates and transforms features offline.
2. Models are trained and registered in MLflow.
3. Approved model version is promoted to `Production` stage.
4. Online features are pushed to Redis.
5. API loads production model metadata and serves predictions.
6. Prometheus scrapes API metrics; Grafana visualizes SLIs/SLOs.

## 2. Environment strategy

Use three environments with isolated infrastructure and data:
- `dev` for feature work
- `staging` for release validation
- `prod` for customer traffic

Per-environment requirements:
- distinct container/image tags
- separate Postgres and Redis instances
- separate MLflow tracking backends
- environment-specific secrets and credentials

## 3. Required production configuration

Set these via environment variables or secret manager, not in source control:

Reference template in this repo:
- `configs/.env.production.template`

- `POSTGRES_USER`
- `POSTGRES_PASSWORD`
- `POSTGRES_DB`
- `MLFLOW_BACKEND_STORE_URI`
- `MLFLOW_ARTIFACT_ROOT`
- `REDIS_HOST`
- `REDIS_PORT`
- `MODEL_NAME`
- `MODEL_STAGE`
- `GRAFANA_ADMIN_PASSWORD`

Hard requirements:
- never use default `admin/admin` credentials in production
- enforce TLS at ingress/load balancer
- rotate secrets periodically
- lock down network access to data stores

Template usage:
1. Copy `configs/.env.production.template` values into your secret manager or CI/CD variable group.
2. Replace all placeholder empty values before deployment.
3. Keep the template tracked, but never commit real secrets.

## 4. Build and release process

## 4.1 Build images

Expected images:
- `fraud-api:<tag>`
- optionally custom images for pipeline workers

Example release tag policy:
- immutable tag: `vYYYY.MM.DD-<git_sha>`
- floating tag for latest stable: `stable`

## 4.2 Validate release candidate

Minimum pre-release checks:
- unit/integration tests pass
- schema/config validation passes
- API health endpoints respond
- model can be loaded from MLflow registry
- smoke inference request returns valid response

## 4.3 Deploy

Suggested strategy:
- rolling deployment for API
- readiness probe gates traffic
- rollback to previous image on failed health checks

## 5. Runtime health checks and probes

API probes to implement and wire to orchestrator:
- liveness endpoint: `/health/live`
- readiness endpoint: `/health/ready`
- metrics endpoint: `/metrics`

Health criteria examples:
- API process responsive within 500 ms
- Redis ping successful
- model loaded and inference-ready

## 6. SLO/SLI baseline

Initial baseline (adjust with real traffic):
- availability: 99.9% monthly
- p95 inference latency: <= 100 ms
- p99 inference latency: <= 250 ms
- non-2xx prediction error rate: < 1%

Tracking metrics:
- request count/rate
- latency histogram
- error counts by type
- model version distribution
- Redis dependency latency/failure rate

## 7. Logging and tracing

Production logging requirements:
- structured JSON logs
- correlation/request ID in every request
- no sensitive fields in logs (card details, PII)
- error logs include stack trace and model version

Retention guidance:
- application logs: at least 30 days hot retention
- audit/security logs: per policy and compliance requirements

## 8. Backup and disaster recovery

Back up:
- Postgres data (MLflow metadata)
- MLflow artifact store
- Redis snapshots if used for recoverable state
- Grafana dashboards/provisioning configs

Recovery targets (starting point):
- RPO: <= 15 minutes
- RTO: <= 60 minutes

Run disaster-recovery exercises at least quarterly.

## 9. Security baseline

- run containers as non-root where possible
- pin base image versions and scan regularly
- keep dependencies patched
- apply least-privilege RBAC for service accounts
- isolate internal services from public ingress

## 10. Current repository gaps before production go-live

The following are required before production cutover:
- implement serving app under `src/serving/`
- add `docker/api.Dockerfile`
- implement training and feature scripts referenced in `dvc.yaml`
- add test coverage and CI gates
- implement authentication/authorization for API and dashboards
- replace local Docker Compose deployment with orchestrator manifests (Kubernetes or managed container platform)

## 11. Go-live checklist

- [ ] Production secrets configured in secret manager
- [ ] API image built, scanned, and signed
- [ ] Rollback plan validated
- [ ] Dashboards and alerts validated in staging
- [ ] On-call ownership and escalation path defined
- [ ] Backup/restore test passed
- [ ] Load test and latency targets validated
- [ ] Security review complete
