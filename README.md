# Breast Cancer — ML System & Monitoring

![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Serving-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-Dashboards-F46800?logo=grafana&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A full **machine-learning system** covering experiment tracking, CI, containerized serving, and live monitoring — not just a model, but the operational scaffolding around it.

## What's Inside

- **Experiment tracking** — MLflow (with a DagsHub remote) logging parameters, metrics, and artifacts.
- **Modeling** — a tuned classifier on the breast-cancer dataset, with automated preprocessing.
- **CI workflow** — reproducible runs via an MLProject + conda environment + Docker (see related repo below).
- **Monitoring & alerting** — a Prometheus exporter scraping serving metrics, Grafana dashboards, and alert rules. Evidence screenshots live in `monitoring-logging/`.

> Credentials (MLflow/DagsHub) are supplied through environment variables, never hardcoded.

## Tech Stack

`MLflow` · `scikit-learn` · `Docker` · `Prometheus` · `Grafana` · `pandas`

## Structure

```
model-building/        # training + tuning scripts, preprocessing
monitoring-logging/    # Prometheus exporter, configs, dashboard & alert screenshots
```

## Related

- Experiment tracking: [DagsHub project](https://dagshub.com/AllsHub/Submission_MLOps_aldomp7)
- Data preprocessing pipeline: [Eksperimen_SML_aldomp7](https://github.com/AllsHub/Eksperimen_SML_aldomp7)
- CI training workflow: [Workflow-CI](https://github.com/AllsHub/Workflow-CI)
