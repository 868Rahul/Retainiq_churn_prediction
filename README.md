# RetainIQ

RetainIQ ranks telecom accounts by churn risk and estimates which contacts fit a retention budget. A shared Python service scores individual accounts, CSV uploads and API requests. The dashboard uses a historical holdout of 1,409 accounts.

![Churn, billing exposure and risk by contract and tenure](docs/images/overview.png)

## Model performance

XGBoost ranked first among 13 configurations by three-fold average precision. The training pipeline reserves separate samples for sigmoid calibration, threshold selection and final evaluation.

| Holdout measure | Result |
| --- | ---: |
| ROC-AUC | 0.8551 |
| Average precision | 0.6809 |
| Precision at 0.29 | 57.1% |
| Recall at 0.29 | 72.2% |

The policy flagged 473 accounts and identified 270 of 374 churners. It missed all eight churners on two-year contracts. Sigmoid calibration increased Brier score from 0.1317 to 0.1332. The [cross-validation results](docs/comparison.csv) include all 13 configurations.

The retention simulator multiplies each score by the monthly bill and applies an assumed response rate. The source data has no verified forecast horizon or campaign outcomes. Treat exposure and estimated returns as scenarios.

## Customer segmentation

K-Means groups accounts by tenure, monthly bill, service count, contract commitment and automatic payment. The dashboard compares observed churn across six groups. The PCA chart projects those five inputs onto two axes.

![Customer segment profiles and PCA projection](docs/images/segments.png)

## Architecture

```mermaid
flowchart TD
    A[Two Telco CSVs] --> B[Validate accounts and reconcile labels]
    B --> C[Stratified data split]
    C --> D[Cross-validation and model selection]
    D --> E[Calibration and threshold selection]
    E --> F[Holdout evaluation]
    C --> G[Behavioral clustering]
    F --> H[MLflow registration and release review]
    G --> H
    H --> I[Active model bundle]
    I --> J[Shared Python scoring service]
    J --> K[Streamlit dashboard]
    J --> L[FastAPI]
    J --> M[Batch CLI]
    J --> N[(SQLite or PostgreSQL)]
    N --> O[Performance monitoring]
```

The [DVC pipeline](dvc.yaml) defines the training stages. The [scoring service](retainiq/service.py) applies the same model and risk thresholds across all three interfaces. [SHAP explanations](retainiq/explain.py) show how individual inputs contribute to the predicted probability.

## Run locally

The repository excludes the raw data and trained models. To train and run RetainIQ, place the two original CSVs in `data/`. The filenames are case-sensitive on Linux.

- `Telco_customer_churn_1.csv`
- `Telco_Customer_Churn_2.csv`

### Docker Compose

Run this command from the repository root.

```sh
docker compose up --build -d --wait
```

The first startup trains and registers a model. Subsequent starts reuse the active release. Use `docker compose down` to stop services and keep the volumes.

Docker and native Python use separate model stores. Keep the services on a trusted local machine. They have no application-level authentication.

### Native Python 3.13

From the project root, create and activate a virtual environment. On Windows use `.venv\Scripts\Activate.ps1` in PowerShell. On Linux use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment before continuing.
python -m pip install -r requirements.txt
python -m retainiq.bootstrap
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Start the API and tracking UI in separate terminals with the same environment active.

```sh
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m mlflow ui --backend-store-uri sqlite:///runtime/tracking.db --host 127.0.0.1 --port 5000
```

### Local service addresses

After startup, copy the address for the service you want into a browser on the same machine. These addresses point to your local installation. There is no public demo.

| Service | Local address |
| --- | --- |
| Streamlit dashboard | `http://127.0.0.1:8501` |
| FastAPI interactive documentation | `http://127.0.0.1:8000/docs` |
| MLflow experiment tracking | `http://127.0.0.1:5000` |

## Scoring and monitoring

For native Python scoring, save the CSV template from **Batch prediction** as `sample.csv` in the repository root. Each row contains 19 account fields. Use `POST /predict` for a single account or `POST /predict/batch` for up to 1,000 accounts. See the [API routes](api/main.py) and [account field definitions](retainiq/data.py) for the request format and accepted values.

```sh
python -m retainiq.service sample.csv predictions.csv
python -m retainiq.monitor --simulate
```

The simulation writes labeled reports under `runtime/monitoring/`. It never promotes or retrains a model.

## Development

After installing the [dependencies](requirements.txt), run

```sh
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The core tests use synthetic accounts. Release and dashboard checks also run when a native model is active. Use `dvc repro` to rebuild changed stages. Registration and promotion are separate operator actions.

Original project by Rahul Singh.
