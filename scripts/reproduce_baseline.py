"""Replay the original balanced logistic search without writing any legacy assets."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def reproduce():
    rows = pd.read_csv("data/merged.csv")
    rows["totalcharges"] = pd.to_numeric(rows.totalcharges, errors="coerce")
    x = rows.drop(columns=["churn", "city", "state", "country"])
    y = rows.churn
    train, test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                x.select_dtypes(include="number").columns,
            ),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
                ),
                x.select_dtypes(exclude="number").columns,
            ),
        ]
    )
    search = GridSearchCV(
        make_pipeline(
            prep,
            LogisticRegression(
                class_weight="balanced", solver="liblinear", max_iter=1000, random_state=42
            ),
        ),
        {"logisticregression__C": [0.01, 0.1, 1, 5, 10]},
        cv=5,
        scoring="f1",
        n_jobs=1,
    ).fit(train, y_train)
    print("Grid", search.best_params_)
    models = {"Rebuilt": search}
    path = Path("models/best_model.pkl")
    if path.exists():
        models["Saved"] = joblib.load(path)
    for key, model in models.items():
        print(
            key,
            dict(
                auc=roc_auc_score(y_test, model.predict_proba(test)[:, 1]),
                train_f1=f1_score(y_train, model.predict(train)),
                test_f1=f1_score(y_test, model.predict(test)),
            ),
        )


if __name__ == "__main__":
    reproduce()
