"""Canonical account schema, integrity checks and deterministic features."""

from pathlib import Path
import json
import hashlib
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import yaml

CFG = yaml.safe_load(Path("params.yaml").read_text())
ROOT = Path(os.getenv("RETAINIQ_REPORTS", "reports"))
ADDONS = (
    "onlinesecurity onlinebackup deviceprotection techsupport streamingtv streamingmovies".split()
)
YN = ["Yes", "No"]
CAT = {
    **dict.fromkeys("partner dependents phoneservice paperlessbilling".split(), YN),
    **dict.fromkeys(ADDONS, YN + ["No internet service"]),
    "gender": ["Female", "Male"],
    "multiplelines": YN + ["No phone service"],
    "internetservice": ["DSL", "Fiber optic", "No"],
    "contract": ["Month-to-month", "One year", "Two year"],
    "paymentmethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
NUM = {"seniorcitizen": 1, "tenure": 1200, "monthlycharges": 100000, "totalcharges": 120000000}
FIELDS = [*NUM, *CAT]
FILES = ["Telco_customer_churn_1.csv", "Telco_Customer_Churn_2.csv"]


def write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()), encoding="utf8"
    )


def validate(x: pd.DataFrame) -> pd.DataFrame:
    if set(x) != set(FIELDS) or not x.columns.is_unique or x.empty:
        raise ValueError(f"Check columns and rows: {set(x) ^ set(FIELDS)}")
    x = x[FIELDS].copy()
    for k, choices in CAT.items():
        if not x[k].isin(choices).all():
            raise ValueError(f"Invalid {k}")
    for k, limit in NUM.items():
        v = pd.to_numeric(x[k].replace(r"^\s*$", np.nan, regex=True), errors="raise").astype(float)
        if (
            (k != "totalcharges" and v.isna().any())
            or not v.dropna().between(0, limit).all()
            or (k in ["tenure", "seniorcitizen"] and (v % 1 != 0).any())
        ):
            raise ValueError(f"Invalid {k}")
        x[k] = v
    for k, parent, absent in [(a, "internetservice", "No internet service") for a in ADDONS] + [
        ("multiplelines", "phoneservice", "No phone service")
    ]:
        if (x[k].eq(absent) != x[parent].eq("No")).any():
            raise ValueError(f"Inconsistent {k} and {parent}")
    return x


def ingest(folder=Path("data")):
    paths = [folder / f for f in FILES]
    a, b = [
        pd.read_csv(p, dtype=str).rename(columns=lambda c: c.strip().lower().replace(" ", ""))
        for p in paths
    ]
    for frame, fields, path in [
        (a, ["customerid", "churnlabel", "churnvalue"], paths[0]),
        (b, ["customerid", "churn", *FIELDS], paths[1]),
    ]:
        missing = set(fields) - set(frame)
        if missing or not frame.columns.is_unique:
            raise ValueError(f"{path.name} missing {sorted(missing)} or ambiguous headers")
        frame["customerid"] = frame.customerid.str.strip()
    a["churnvalue"] = pd.to_numeric(a.churnvalue, errors="raise")
    for d in (a, b):
        if d.customerid.fillna("").str.strip().eq("").any() or d.customerid.duplicated().any():
            raise ValueError("Missing or duplicate ID")
    joined = b.merge(
        a[["customerid", "churnlabel", "churnvalue"]], how="outer", validate="1:1", indicator=True
    )
    if (
        not joined._merge.eq("both").all()
        or not joined.churn.isin(YN).all()
        or not joined.churn.eq(joined.churnlabel).all()
        or not joined.churnvalue.eq(joined.churn.eq("Yes").astype(int)).all()
    ):
        raise ValueError("Unmatched keys or inconsistent targets")
    x = validate(joined[FIELDS])
    y = joined.churnvalue.astype(int)
    if len(y.unique()) != 2 or y.value_counts().min() < 30:
        raise ValueError("Insufficient examples of both outcomes")
    quality = dict(
        rows=len(x),
        class_counts={str(k): int(v) for k, v in y.value_counts().items()},
        positive_rate=y.mean(),
        missing=x.isna().sum().to_dict(),
        duplicate_profiles=int(x.duplicated().sum()),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    return x.assign(churn=y), quality


def split(d):
    def take(data, size):
        return train_test_split(data, test_size=size, stratify=data.churn, random_state=CFG["seed"])

    dev, test = take(d, 0.2)
    train, reserve = take(dev, 0.25)
    cal, policy = take(reserve, 0.5)
    return train, cal, policy, test


def engineer(x):
    count = x[ADDONS + ["phoneservice", "multiplelines"]].eq("Yes").sum(
        axis=1
    ) + x.internetservice.ne("No").astype(int)
    return x.assign(
        services=count,
        unit_charge=x.monthlycharges / count.clip(lower=1),
        automatic=x.paymentmethod.str.contains("automatic").astype(int),
        early=x.tenure.le(6).astype(int),
        commitment=x.contract.map(dict(zip(CAT["contract"], range(3)))),
    )


def preprocess(extra=False, select=False):
    cols = list(NUM) + (
        ["services", "unit_charge", "automatic", "early", "commitment"] if extra else []
    )
    cats = [k for k in CAT if not select or k not in ["gender", "partner", "dependents"]]
    if select:
        cols.remove("seniorcitizen")
    transformer = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cols),
            (
                "category",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                cats,
            ),
        ]
    )
    return make_pipeline(FunctionTransformer(engineer), transformer) if extra else transformer


if __name__ == "__main__":
    import sys

    d, q = ingest(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data"))
    write(ROOT / "quality.json", q)
    d.to_pickle(ROOT / "validated.pkl")
    print(q)
