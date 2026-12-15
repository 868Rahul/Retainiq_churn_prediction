# RetainIQ

RetainIQ ranks telecom accounts by churn risk and estimates which contacts fit a retention budget. A shared Python service scores individual accounts, CSV uploads and API requests. The dashboard uses a historical holdout of 1,409 accounts.

![Churn, billing exposure and risk by contract and tenure](docs/images/overview.png)

## Run locally

Place the two original CSVs in `data/`. The filenames are case-sensitive on Linux.

- `Telco_customer_churn_1.csv`
- `Telco_Customer_Churn_2.csv`

With Docker Compose installed, run from the repository root

```sh
docker compose up --build -d --wait
```

The first startup trains and registers a model. Subsequent starts reuse the active release. Open the [dashboard](http://127.0.0.1:8501), [API reference](http://127.0.0.1:8000/docs) or [MLflow](http://127.0.0.1:5000). Use `docker compose down` to stop services and keep the volumes.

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

## Development

After installing the [dependencies](requirements.txt), run

```sh
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The core tests use synthetic accounts. Release and dashboard checks also run when a native model is active. Use `dvc repro` to rebuild changed stages. Registration and promotion are separate operator actions.

## Scoring and monitoring

Download the CSV template from Batch prediction. Each row contains 19 account fields. Use `POST /predict` for a single account or `POST /predict/batch` for up to 1,000 accounts. The [OpenAPI schema](http://127.0.0.1:8000/docs) lists the required fields and accepted values.

```sh
python -m retainiq.service sample.csv predictions.csv
python -m retainiq.monitor --simulate
```

The simulation writes labeled reports under `runtime/monitoring/`. It never promotes or retrains a model.

![Customer segment profiles and PCA projection](docs/images/segments.png)

Original project by Rahul Singh.
