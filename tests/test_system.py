"""Synthetic integration coverage without customer data or the active registry."""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from fastapi.testclient import TestClient
import joblib
from retainiq import data, registry, service, database, train, analytics, monitor
from api.main import app


@pytest.fixture
def accounts(tmp_path):
    rng = np.random.default_rng(5)
    n = 500
    frame = pd.DataFrame({k: rng.choice(v, n) for k, v in data.CAT.items()})
    for k in data.ADDONS:
        frame[k] = np.where(
            frame.internetservice == "No", "No internet service", rng.choice(data.YN, n)
        )
    frame["multiplelines"] = np.where(
        frame.phoneservice == "No", "No phone service", rng.choice(data.YN, n)
    )
    frame["tenure"] = rng.integers(0, 73, n)
    frame["monthlycharges"] = rng.uniform(20, 110, n)
    frame["totalcharges"] = frame.monthlycharges * frame.tenure
    frame.loc[0, "totalcharges"] = np.nan
    frame["seniorcitizen"] = rng.integers(0, 2, n)
    frame["customerID"] = ["C" + str(i) for i in range(n)]
    frame["Churn"] = np.where(frame.tenure + rng.normal(0, 15, n) < 25, "Yes", "No")
    frame.to_csv(tmp_path / data.FILES[1], index=False)
    pd.DataFrame(
        {
            "CustomerID": frame.customerID,
            "Churn Label": frame.Churn,
            "Churn Value": frame.Churn.eq("Yes").astype(int),
            "CLTV": 1,
            "Churn Score": 100,
        }
    ).to_csv(tmp_path / data.FILES[0], index=False)
    return data.ingest(tmp_path)[0]


def test_ingestion(accounts, tmp_path):
    assert set(accounts) == set(data.FIELDS + ["churn"])
    sets = data.split(accounts)
    assert sum(map(len, sets)) == len(set.union(*(set(s.index) for s in sets)))
    path = tmp_path / data.FILES[1]
    frame = pd.read_csv(path)
    pd.concat([frame, frame.head(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        data.ingest(tmp_path)


def test_transform(accounts):
    x = accounts[data.FIELDS]
    transformer = data.preprocess(True).fit(x)
    assert np.isfinite(transformer.transform(x.assign(contract="Unexpected"))).all()
    assert (data.engineer(x).services >= 0).all()
    for bad in [x.assign(contract="Unexpected"), x.assign(tenure=-1), x.assign(churn=1)]:
        with pytest.raises(ValueError):
            data.validate(bad)


@pytest.mark.parametrize("i", [0, 1, 2])
def test_boundaries(i):
    bands = [0.15, 0.3, 0.65]
    t = bands[i]
    for value, level in [(np.nextafter(t, 0), i), (t, i + 1), (np.nextafter(t, 1), i + 1)]:
        assert analytics.risk(value, bands) == analytics.LEVELS[level]


def test_drift_campaign():
    x = pd.DataFrame({"tenure": [1, 2, 3]})
    assert not monitor.drift(x, x)[0]["flag"]
    assert monitor.drift(x, x * 10)[0]["flag"]
    d = pd.DataFrame({"exposure": [10, 60, 50]})
    chosen, stats = analytics.campaign(d, 9, 3, 2, 0.5, 2)
    assert chosen.index.tolist() == [1] and stats["net"] == 25
    assert analytics.campaign(d, 0, 3, 2, 0.5, 2)[1]["roi"] is None


def test_pipeline_api(accounts, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(registry, "HOME", tmp_path)
    monkeypatch.setattr(database, "engine", create_engine("sqlite:///" + str(tmp_path / "test.db")))
    accounts.to_pickle(tmp_path / "validated.pkl")
    data.write(tmp_path / "quality.json", {})
    train.train(smoke=True)
    train.evaluate()
    folder = registry.release(1)
    folder.mkdir(parents=True)
    b = joblib.load(tmp_path / "candidate/fit.joblib")
    b["cluster"], b["names"], _, _ = analytics.cluster(data.split(accounts)[0][data.FIELDS])
    joblib.dump(b, folder / "bundle.joblib")
    data.write(tmp_path / "active.json", {"current": "1"})
    x = accounts[data.FIELDS].iloc[[1]].copy()
    row = x.iloc[0].to_dict()
    for k in ["seniorcitizen", "tenure"]:
        row[k] = int(row[k])
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=dict(row, churn=1)).status_code == 422
    assert client.post("/predict/batch", json=[]).status_code == 422
    inconsistent = dict(row, phoneservice="No", multiplelines="Yes")
    for endpoint in ["/predict", "/segment", "/predict/batch"]:
        payload = [row, inconsistent] if endpoint.endswith("batch") else inconsistent
        response = client.post(endpoint, json=payload)
        assert response.status_code == 422
        assert "multiplelines" in response.json()["detail"]
    assert database.history("1").empty
    expected = service.predict(x, log=False)[0]["churn_probability"]
    service.load.cache_clear()
    single = client.post("/explain", json=row).json()
    assert 0 <= expected <= 1
    assert single["churn_probability"] == pytest.approx(expected)
    assert single["baseline"] + sum(single["contributions"].values()) == pytest.approx(expected)
    assert client.post("/predict/batch", json=[row, row]).json()[1][
        "churn_probability"
    ] == pytest.approx(expected)
    assert client.post("/segment", json=row).json()["segment"] == single["segment"]
    database.feedback(single["event_id"], 1)
    assert database.history("1").outcome.sum() == 1
    result, errors = service.batch(pd.concat([x, x.assign(tenure=-2)]), folder)
    assert len(result) == len(errors) == 1


def test_rollback(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(registry, "HOME", tmp_path)
    monkeypatch.setattr(registry, "tracking", Mock())
    for v, prev in [("1", None), ("2", "1")]:
        folder = registry.release(v)
        data.write(
            folder / "comparison.json",
            dict(previous=prev, candidate=dict(auc=0.85, brier=0.15, ap=0.7)),
        )
        joblib.dump({}, folder / "bundle.joblib")
        registry.switch(v)
    registry.switch(rollback=True)
    assert registry.active()["current"] == "1"
    assert not registry.passes(dict(candidate=dict(auc=0.3, brier=0.3)))
