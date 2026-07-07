# Customer Churn Prediction API

An end-to-end machine learning system that predicts telecom customer churn and
serves predictions in real time via a REST API — built to demonstrate the
full ML lifecycle, not just model training in a notebook.

**Pipeline:** raw data → preprocessing → ensemble model comparison → best
model selection → containerized FastAPI service → CI-tested & Docker-deployed.

## Why this project

Most student ML projects stop at a Jupyter notebook with a printed accuracy
score. This one goes further: the trained model is wrapped in a production-style
API, containerized, covered by automated tests, and validated in CI on every
push — the same shape as an ML system a company would actually deploy.

## Architecture

```
data/telco_churn.csv          Raw dataset (IBM Telco Customer Churn, 7,043 customers)
      │
      ▼
model/train.py                Cleans data, trains 3 ensemble models,
                               picks the best by ROC-AUC, saves the
                               full pipeline (preprocessing + model)
      │
      ▼
model/churn_pipeline.joblib   Single serialized artifact — no train/serve skew
      │
      ▼
app/main.py (FastAPI)         Loads the artifact at startup, exposes
                               /predict and /health endpoints
      │
      ▼
Docker + docker-compose        One-command containerized deployment
      │
      ▼
GitHub Actions CI              Retrains, tests, and builds the image
                               automatically on every push
```

## Models compared

Three ensemble methods were trained on an 80/20 stratified split and compared
by ROC-AUC on the held-out test set:

| Model              | ROC-AUC | Accuracy | F1 (churn class) |
|---------------------|---------|----------|-------------------|
| **Random Forest**   | **0.844** | 0.806  | 0.581             |
| Gradient Boosting    | 0.843   | 0.803    | 0.583             |
| XGBoost              | 0.841   | 0.798    | 0.577             |

Random Forest was selected and is the model served by the API. All three are
close, which is expected — the value here is in the *comparison methodology*,
not squeezing out the last 0.5% of AUC.

## Project structure

```
churn-project/
├── data/
│   └── telco_churn.csv
├── model/
│   ├── train.py              # Training + model selection pipeline
│   ├── churn_pipeline.joblib # Serialized best model (generated)
│   └── metrics.json          # Comparison results (generated)
├── app/
│   ├── main.py                # FastAPI app + endpoints
│   └── schemas.py             # Pydantic request/response models
├── tests/
│   └── test_api.py            # API test suite (pytest)
├── .github/workflows/ci.yml   # CI: train → test → build Docker image
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Running it

### Locally

```bash
pip install -r requirements.txt
python model/train.py          # trains models, saves churn_pipeline.joblib
uvicorn app.main:app --reload  # starts the API on http://localhost:8000
```

### With Docker

```bash
docker compose up --build
```

The API will be live at `http://localhost:8000`. Interactive docs (Swagger UI)
are auto-generated at `http://localhost:8000/docs`.

### Running tests

```bash
pytest tests/ -v
```

## API usage

**Health check**
```bash
curl http://localhost:8000/health
```

**Predict churn**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
```

Response:
```json
{
  "churn_probability": 0.5536,
  "churn_prediction": "Yes",
  "model_used": "random_forest"
}
```

## Dataset

[IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) —
7,043 customers, 19 features (demographics, account info, services subscribed),
binary churn label.

## Tech stack

`scikit-learn` · `XGBoost` · `pandas` · `FastAPI` · `Pydantic` · `Docker` ·
`pytest` · `GitHub Actions`

## Possible extensions

- SHAP-based explainability endpoint (`/explain`) for per-prediction feature importance
- Hyperparameter tuning via `GridSearchCV` / `Optuna`
- Model versioning and drift monitoring
- Deploy to a cloud provider (Render, Railway, or AWS ECS) with a public demo link
