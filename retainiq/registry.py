"""Local release snapshots with explicit operator control."""

import json
import os
import shutil
import subprocess
import platform
from importlib.metadata import distributions
from pathlib import Path
import joblib
import pandas as pd
from retainiq.data import ROOT, CFG, FIELDS, write, split
from retainiq.evaluation import metrics

HOME = Path(os.getenv("RETAINIQ_HOME", "runtime"))
NAME = "RetainIQ"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def active():
    path = HOME / "active.json"
    return read(path) if path.exists() else {}


def release(version=None):
    v = version or active().get("current")
    if not v:
        raise FileNotFoundError("No active release. Register and promote a candidate.")
    return HOME / "versions" / str(int(v))


def tracking():
    import mlflow

    HOME.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///runtime/tracking.db"))
    return mlflow


def register():
    ml = tracking()
    ml.set_experiment(NAME)
    out = ROOT / "candidate"
    s = read(out / "selection.json")
    test = read(out / "test.json")["calibrated"]
    b = joblib.load(out / "bundle.joblib")
    if s["quality"] != read(ROOT / "quality.json") or s["config"] != CFG:
        raise ValueError("Data or configuration changed. Rebuild before registration.")
    if b["bands"] != s["bands"]:
        raise ValueError("Mismatched policy. Run every pipeline stage.")
    val = split(pd.read_pickle(ROOT / "validated.pkl"))[2]
    actual = metrics(val.churn, b["model"].predict_proba(val[FIELDS])[:, 1], b["bands"][1])
    if any(abs(actual[k] - v) > 1e-6 for k, v in s["validation"].items()):
        raise ValueError("Candidate validation mismatch. Rebuild before registration.")
    previous = active().get("current")
    comparison = dict(previous=previous, candidate=s["validation"])
    if previous:
        old = joblib.load(release() / "bundle.joblib")
        comparison["incumbent"] = metrics(
            val.churn, old["model"].predict_proba(val[FIELDS])[:, 1], old["bands"][1]
        )
    write(out / "comparison.json", comparison)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = "unknown"
    with ml.start_run(run_name=s["winner"]) as run:
        ml.log_dict({dist.name: dist.version for dist in distributions()}, "environment.json")
        ml.log_artifact("params.yaml")
        info = ml.sklearn.log_model(
            b["model"],
            name="classifier",
            pip_requirements="requirements.txt",
            serialization_format="cloudpickle",
        )
        ml.log_params(
            dict(
                **s["config"],
                git=commit,
                python=platform.python_version(),
                model_type=s["winner"],
                features=",".join(FIELDS),
                dataset=str(s["quality"]["sha256"]),
                estimator=s["parameters"][:5000],
            )
        )
        ml.log_metrics({"test_" + k: v for k, v in test.items() if isinstance(v, (int, float))})
        ml.log_metrics({"validation_" + k: v for k, v in actual.items()})
        for row in pd.read_csv(out / "comparison.csv").to_dict("records"):
            name = row.pop("model")
            ml.log_metrics({name + "_" + k: v for k, v in row.items()})
        for path in out.iterdir():
            if path.suffix in [".png", ".csv", ".json"] and path.name != "portfolio.csv":
                ml.log_artifact(str(path))
        ml.log_artifact("requirements.txt")
        ml.log_artifact(str(out / "bundle.joblib"))
        version = str(ml.register_model(info.model_uri, NAME).version)
        dest = release(version)
        shutil.copytree(out, dest)
        write(dest / "run.json", dict(version=version, run_id=run.info.run_id))
        ml.MlflowClient().set_registered_model_alias(NAME, "challenger", version)
        print("Registered", version)
        return version


def passes(comp):
    new = comp["candidate"]
    old = comp.get("incumbent")
    return (
        new["auc"] >= CFG["min_auc"]
        and new["brier"] <= CFG["max_brier"]
        and (
            not old
            or (
                new["ap"] + CFG["ap_tolerance"] >= old["ap"]
                and new["brier"] <= old["brier"] + CFG["brier_tolerance"]
            )
        )
    )


def switch(version=None, rollback=False):
    state = active()
    v = state.get("previous") if rollback else str(int(version))
    if not v:
        raise ValueError("No previous version")
    folder = release(v)
    if v == state.get("current"):
        raise ValueError("Already active")
    if not rollback:
        comp = read(folder / "comparison.json")
        if comp["previous"] != state.get("current") or not passes(comp):
            raise ValueError("Failed gate or stale comparison")
    joblib.load(folder / "bundle.joblib")
    pending = HOME / "pending.json"
    write(pending, dict(current=v, previous=state.get("current")))
    tracking().MlflowClient().set_registered_model_alias(NAME, "champion", v)
    pending.replace(HOME / "active.json")
    print(active())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["register", "promote", "rollback"])
    parser.add_argument("version", nargs="?", type=int)
    args = parser.parse_args()
    if args.action == "register":
        register()
    elif args.action == "rollback":
        switch(rollback=True)
    elif args.version:
        switch(args.version)
    else:
        parser.error("Supply a registered version")
