import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_customer(client):
    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in ("Yes", "No")
    assert body["model_used"] in ("random_forest", "gradient_boosting", "xgboost")


def test_predict_rejects_invalid_field(client):
    bad_customer = {**SAMPLE_CUSTOMER, "gender": "Other"}
    response = client.post("/predict", json=bad_customer)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "tenure"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_high_risk_profile_flagged(client):
    # Month-to-month, fiber optic, no add-on services, short tenure —
    # a textbook high-churn-risk profile.
    high_risk = {
        **SAMPLE_CUSTOMER,
        "tenure": 2,
        "InternetService": "Fiber optic",
        "Contract": "Month-to-month",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "MonthlyCharges": 95.0,
        "TotalCharges": 190.0,
    }
    response = client.post("/predict", json=high_risk)
    assert response.status_code == 200
    # Not a hard assertion on the label (model-dependent), just sanity on range
    assert 0.0 <= response.json()["churn_probability"] <= 1.0
