"""Select on development folds and freeze decisions before evaluation."""

import json
import pickle
import time
import sys
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_score, learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import make_pipeline
from imblearn.pipeline import make_pipeline as sampled_pipeline
from imblearn.over_sampling import RandomOverSampler
from retainiq.data import CFG, ROOT, FIELDS, preprocess, split, write
from retainiq.evaluation import policy, metrics, report

SEED = CFG["seed"]


def logistic(**kw):
    return LogisticRegression(max_iter=800, random_state=SEED, **kw)


def candidates(smoke):
    yield "Prior", make_pipeline(preprocess(), DummyClassifier(strategy="prior"))
    yield "Logistic", make_pipeline(preprocess(), logistic())
    if smoke:
        return
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    yield "Reduced", make_pipeline(preprocess(select=True), logistic())
    yield "Engineered", make_pipeline(preprocess(True), logistic())
    yield "Weighted", make_pipeline(preprocess(), logistic(class_weight="balanced"))
    yield (
        "Resampled",
        sampled_pipeline(preprocess(), RandomOverSampler(random_state=SEED), logistic()),
    )
    for name, model in [
        ("Tree", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEED)),
        ("Forest", RandomForestClassifier(max_depth=9, n_estimators=120, random_state=SEED)),
        ("Gradient", GradientBoostingClassifier(random_state=SEED)),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=90, max_depth=3, learning_rate=0.07, n_jobs=1, random_state=SEED
            ),
        ),
        (
            "LightGBM",
            LGBMClassifier(
                n_estimators=80,
                num_leaves=12,
                learning_rate=0.06,
                n_jobs=1,
                verbosity=-1,
                random_state=SEED,
            ),
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=100,
                depth=5,
                random_seed=SEED,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            ),
        ),
    ]:
        yield name, make_pipeline(preprocess(), model)


def tune(x, y, cv, out):
    import optuna

    def objective(trial):
        c = trial.suggest_float("C", 0.001, 30, log=True)
        extra = trial.suggest_categorical("features", [False, True])
        return cross_val_score(
            make_pipeline(preprocess(extra), logistic(C=c)),
            x,
            y,
            cv=cv,
            scoring="average_precision",
        ).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=CFG["trials"])
    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    best = study.best_params
    write(out / "best.json", best)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([t.value for t in study.trials], "o-")
    axes[0].set(title="CV average precision", xlabel="Trial")
    if len(set(t.value for t in study.trials)) > 1:
        importance = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=SEED)
        )
        axes[1].bar(list(importance), list(importance.values()))
        axes[1].set_title("Exploratory parameter importance")
    fig.savefig(out / "optimization.png")
    plt.close(fig)
    return make_pipeline(preprocess(best["features"]), logistic(C=best["C"]))


def train(smoke=False):
    out = ROOT / "candidate"
    out.mkdir(parents=True, exist_ok=True)
    train, cal, val, _ = split(pd.read_pickle(ROOT / "validated.pkl"))
    x, y = train[FIELDS], train.churn
    cv = StratifiedKFold(CFG["folds"], shuffle=True, random_state=SEED)
    models = dict(candidates(smoke))
    if not smoke and CFG["trials"]:
        models["Tuned"] = tune(x, y, cv, out)
    rows = []
    for name, pipe in models.items():
        scores = cross_validate(
            pipe,
            x,
            y,
            cv=cv,
            scoring=[
                "average_precision",
                "roc_auc",
                "neg_brier_score",
                "accuracy",
                "precision_macro",
                "recall",
                "f1",
                "neg_log_loss",
            ],
            return_train_score=True,
            error_score="raise",
        )
        start = time.perf_counter()
        pipe.fit(x, y)
        duration = time.perf_counter() - start
        sample = x.iloc[:1]
        start = time.perf_counter()
        for _ in range(10):
            pipe.predict_proba(sample)
        row = dict(
            model=name,
            fit_s=duration,
            ms=(time.perf_counter() - start) * 100,
            bytes=len(pickle.dumps(pipe)),
            train_ap=scores["train_average_precision"].mean(),
        )
        for k, v in scores.items():
            if k.startswith("test_"):
                row[k[5:]] = v.mean()
                row[k[5:] + "_sd"] = v.std()
        rows.append(row)
        print(name, row["average_precision"], flush=True)
    table = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    table.to_csv(out / "comparison.csv", index=False)
    shortlist = table[
        (table.average_precision >= table.average_precision.max() - CFG["ap_tolerance"])
        & (table.model != "Prior")
    ]
    if shortlist.empty:
        raise ValueError("No competitive classifier")
    # Prefer compact logistic models within the AP margin, then Brier and latency.
    ordered = shortlist.assign(
        simple=shortlist.model.isin(["Logistic", "Reduced", "Tuned", "Engineered"])
    )
    winner = (
        ordered.sort_values(["simple", "neg_brier_score", "ms"], ascending=[False, False, True])
        .iloc[0]
        .model
    )
    base = models[winner]
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(
        cal[FIELDS], cal.churn
    )
    raw = base.predict_proba(val[FIELDS])[:, 1]
    p = calibrated.predict_proba(val[FIELDS])[:, 1]
    bands, curve = policy(val.churn, p)
    curve.to_csv(out / "thresholds.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    table.plot.barh(
        x="model", y="average_precision", ax=axes[0], legend=False, title="CV average precision"
    )
    curve.plot(x="threshold", y=["precision", "recall", "f1", "share"], ax=axes[1])
    axes[1].axvline(bands[1], color="black", ls="--")
    sizes, tr, va = learning_curve(
        base,
        x,
        y,
        cv=cv,
        scoring="average_precision",
        train_sizes=[0.25, 0.5, 0.75, 1.0],
        shuffle=True,
        random_state=SEED,
    )
    for label, v in [("Fit", tr), ("Validation", va)]:
        axes[2].plot(sizes, v.mean(axis=1), label=label)
    axes[2].legend()
    axes[2].set(title="Learning curve - AP", xlabel="Training rows")
    fig.tight_layout()
    fig.savefig(out / "selection.png")
    plt.close(fig)
    joblib.dump(
        dict(model=calibrated, base=base, bands=bands, background=x.sample(24, random_state=SEED)),
        out / "fit.joblib",
    )
    write(
        out / "selection.json",
        dict(
            winner=winner,
            bands=bands,
            validation=metrics(val.churn, p, bands[1]),
            original=metrics(val.churn, raw, bands[1]),
            config=CFG,
            quality=json.loads((ROOT / "quality.json").read_text()),
            parameters=str(base),
            estimators={
                name: {k: str(v) for k, v in pipe.steps[-1][1].get_params().items()}
                for name, pipe in models.items()
            },
        ),
    )
    print(winner, bands)


def evaluate():
    out = ROOT / "candidate"
    b = joblib.load(out / "fit.joblib")
    test = split(pd.read_pickle(ROOT / "validated.pkl"))[-1]
    p, raw = [b[k].predict_proba(test[FIELDS])[:, 1] for k in ["model", "base"]]
    t = b["bands"][1]
    result = report(test.churn.to_numpy(), p, raw, t, out)
    write(out / "test.json", dict(calibrated=result, original=metrics(test.churn, raw, t)))
    print(result)
    test.assign(
        probability=p,
        false_positive=(p >= t) & test.churn.eq(0),
        false_negative=(p < t) & test.churn.eq(1),
        confident_error=np.abs(test.churn - p) > 0.8,
    ).to_pickle(out / "holdout.pkl")


if __name__ == "__main__":
    if "evaluate" in sys.argv:
        evaluate()
    else:
        train("--smoke" in sys.argv)
