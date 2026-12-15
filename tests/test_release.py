"""Check a complete local release without persisting synthetic traffic."""

from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from api.main import app
from retainiq import database, registry, service
from retainiq.data import FIELDS


@pytest.mark.skipif(not Path("runtime/active.json").exists(), reason="No local release")
def test_active_release(tmp_path, monkeypatch):
    monkeypatch.setattr(
        database, "engine", create_engine("sqlite:///" + str(tmp_path / "events.db"))
    )
    client = TestClient(app)
    folder = registry.release()
    for route in (
        "/health",
        "/model/info",
        "/model/metrics",
        "/analytics/overview",
        "/analytics/risk-distribution",
        "/monitoring/status",
    ):
        response = client.get(route)
        assert response.status_code == 200, route
    d = pd.read_csv(folder / "portfolio.csv")
    x = d[FIELDS].head(1)
    row = x.iloc[0].to_dict()
    for k in ["seniorcitizen", "tenure"]:
        row[k] = int(row[k])
    if pd.isna(row["totalcharges"]):
        row["totalcharges"] = None
    result = client.post("/predict", json=row).json()
    assert result["churn_probability"] == pytest.approx(d.probability.iloc[0])
    assert result["baseline"] + sum(result["contributions"].values()) == pytest.approx(
        d.probability.iloc[0], abs=1e-6
    )
    database.feedback(result["event_id"], 1)
    assert client.get("/monitoring/status").json()["labeled"] == 1
    out, errors = service.batch(d[FIELDS].head(10), folder)
    assert not errors and len(out) == 10
    assert out.sort_values("line").churn_probability.tolist() == pytest.approx(
        d.probability.head(10).tolist()
    )
