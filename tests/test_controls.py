"""Regression cases for operator safeguards and model policy."""

import json
import numpy as np
import pandas as pd
import pytest
from retainiq import analytics, data, evaluation, registry, monitor, retrain


def test_exact_campaign_budget():
    accounts = pd.DataFrame({"exposure": [10.0, 12.0, 13.0, 14.0]})
    rows, summary = analytics.campaign(accounts, 0.9, 0.1, 0.2, 0.4, 4)
    assert len(rows) == 3 and summary["cost"] == 0.9


def test_cost_and_capacity(monkeypatch):
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.35, 0.4, 0.8])
    monkeypatch.setitem(data.CFG, "capacity", 0.25)
    bands, table = evaluation.policy(y, p)
    assert (p >= bands[1]).mean() <= 0.25
    assert (
        table.loc[table.threshold == bands[1], "cost"].iloc[0]
        == table[table.share <= 0.25].cost.min()
    )
    monkeypatch.setitem(data.CFG, "threshold", 0.35)
    bands, _ = evaluation.policy(y, p)
    assert analytics.risk(0.35, bands) == "High"
    monkeypatch.setitem(data.CFG, "threshold", 1.0)
    with pytest.raises(ValueError):
        evaluation.policy(y, p)


def test_quality_flags():
    train = pd.DataFrame({"contract": ["Two year"] * 4, "totalcharges": [1.0, 2.0, 3.0, 4.0]})
    current = train.copy()
    current.loc[0, "contract"] = "new"
    current.loc[1, "totalcharges"] = np.nan
    categories, totals = monitor.drift(train, current)
    assert categories["flag"] and categories["unexpected"] == 1
    assert totals["flag"] and totals["missing"] == 0.25


def test_class_and_schema_checks(tmp_path):
    a = pd.DataFrame(
        {"CustomerID": ["A", "B"], "Churn Label": ["Yes", "No"], "Churn Value": [1, 0]}
    )
    b = pd.DataFrame({k: [choices[0]] * 2 for k, choices in data.CAT.items()})
    for k in data.NUM:
        b[k] = 1
    b["customerid"] = ["A", "B"]
    b["churn"] = ["Yes", "No"]
    a.to_csv(tmp_path / data.FILES[0], index=False)
    path = tmp_path / data.FILES[1]
    b.drop(columns="tenure").to_csv(path, index=False)
    with pytest.raises(ValueError, match="tenure"):
        data.ingest(tmp_path)
    b.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Insufficient"):
        data.ingest(tmp_path)
    b.assign(churn="No").to_csv(path, index=False)
    with pytest.raises(ValueError, match="targets"):
        data.ingest(tmp_path)
    b.assign(customerid=["A", "C"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unmatched"):
        data.ingest(tmp_path)


def test_missing_release_and_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "HOME", tmp_path)
    with pytest.raises(FileNotFoundError):
        registry.release()
    with pytest.raises(ValueError, match="No previous"):
        registry.switch(rollback=True)
    incumbent = dict(ap=0.7, brier=0.15, auc=0.83)
    assert not registry.passes(dict(incumbent=incumbent, candidate=dict(incumbent, ap=0.65)))
    assert not registry.passes(dict(incumbent=incumbent, candidate=dict(incumbent, brier=0.16)))
    data.write(registry.release(3) / "comparison.json", dict(previous="2", candidate=incumbent))
    with pytest.raises(ValueError, match="stale"):
        registry.switch(3)
    assert registry.active() == {}


def test_refresh_isolation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(retrain.subprocess, "run", lambda args, **opts: calls.append((args, opts)))
    out = retrain.rebuild(tmp_path, True)
    assert out.is_dir() and not (out / "active.json").exists()
    assert all(opts["env"]["RETAINIQ_REPORTS"] == str(out) and opts["check"] for _, opts in calls)
    assert calls[-1][0][-1] == "register" and "promote" not in json.dumps(
        [args for args, _ in calls]
    )
