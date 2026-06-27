# Production Operations Runbook

This runbook covers day-2 operations for the Real-time ML System in production.

## 1. Ownership and escalation

Define and maintain:
- service owner (primary)
- secondary on-call
- escalation manager
- platform/infrastructure contact

Minimum policy:
- acknowledge critical alerts within 5 minutes
- engage secondary on-call if unresolved in 15 minutes
- declare incident if user impact is confirmed

## 2. Core operational checks

Daily checks:
- API availability and readiness
- prediction error rate trend
- p95 and p99 latency trend
- MLflow availability and registry access
- Redis connectivity and memory pressure
- scrape health in Prometheus
- dashboard and alert health in Grafana

Weekly checks:
- dependency vulnerability scan status
- backup completion and restore test sample
- storage growth and retention compliance

## 3. Standard operating procedures

## 3.1 Deploy new API version

1. Confirm release artifact and image tag are approved.
2. Deploy to staging and run smoke tests.
3. Validate model loading and one end-to-end prediction path.
4. Deploy to production using rolling update.
5. Watch errors, latency, and saturation for 15-30 minutes.
6. Close deployment once metrics are stable.

## 3.2 Promote model version

1. Validate candidate model metrics in MLflow.
2. Confirm policy thresholds are met.
3. Promote model to `Production` stage.
4. Trigger API model refresh/restart process.
5. Verify active model version in logs and metrics labels.
6. Monitor fraud-score distribution and error trend.

## 3.3 Roll back API

Trigger rollback if:
- sustained error-rate increase above threshold
- readiness failures continue beyond retry window
- severe latency regression

Rollback steps:
1. Redirect traffic to previous stable image.
2. Confirm readiness and baseline latency recovery.
3. Keep incident open until root cause is identified.

## 4. Incident response playbooks

## 4.1 API returning 5xx spikes

Immediate actions:
1. Check latest deployment and config changes.
2. Inspect API logs for stack traces and dependency timeouts.
3. Check Redis and MLflow connectivity from API runtime.
4. Roll back if impact persists.

Diagnostics:
- error class distribution
- timeout patterns
- model load failures

## 4.2 Latency degradation

Immediate actions:
1. Check CPU, memory, and connection pool saturation.
2. Inspect Redis latency and network path.
3. Verify model inference timing and payload size changes.
4. Scale API replicas or roll back recent changes.

## 4.3 Model-serving mismatch

Symptoms:
- wrong model version served
- sudden score distribution shift

Actions:
1. Verify `MODEL_NAME` and `MODEL_STAGE` env values.
2. Check MLflow registry current stage assignments.
3. Confirm API startup logs show expected model artifact.
4. Re-deploy with corrected config or roll back model stage.

## 5. Observability requirements

Minimum dashboard panels:
- request rate
- p50/p95/p99 latency
- 4xx/5xx rates
- model version split
- Redis dependency latency and failure count
- container CPU/memory/restarts

Minimum alert set:
- high 5xx error rate
- readiness check failures
- p95 latency breach
- Prometheus target down
- Redis dependency unavailable

## 6. Post-incident template

Capture the following after every Sev-1/Sev-2 incident:
- timeline (start, detect, mitigate, resolve)
- user/business impact
- root cause
- contributing factors
- corrective actions
- preventive actions with owners and due dates

## 7. Change management

All production changes should include:
- linked ticket/work item
- risk assessment
- rollback plan
- verification steps
- post-change observation window

## 8. Production readiness gate

Do not mark service as production-ready until all are true:
- automated tests exist and run in CI
- deploy and rollback tested in staging
- dashboards and alerts are active
- on-call runbook is published
- backup and restore process verified
- security controls and secret management enforced
