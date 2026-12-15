"""Attach training-only segmentation and explanatory diagnostics."""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from retainiq.data import FIELDS, ROOT, CFG, split
from retainiq.analytics import cluster, behavior, portfolio
from retainiq.explain import explain


def analyze():
    import shap

    out = ROOT / "candidate"
    b = joblib.load(out / "fit.joblib")
    train, _, val, _ = split(pd.read_pickle(ROOT / "validated.pkl"))
    b["cluster"], b["names"], pca, table = cluster(train[FIELDS])
    table.to_csv(out / "clusters.csv", index=False)
    joblib.dump(b, out / "bundle.joblib")
    train[FIELDS].to_pickle(out / "reference.pkl")
    test = pd.read_pickle(out / "holdout.pkl")
    d = portfolio(b, test[FIELDS])
    d[["PC1", "PC2"]] = pca.transform(behavior(d))
    d["churn"] = test.churn
    d["months"] = pd.cut(d.tenure, [-1, 6, 12, 24, 48, float("inf")]).astype(str)
    d.index.name = "row"
    d.to_csv(out / "portfolio.csv")
    for col in ["segment", "months", "contract"]:
        test.assign(group=d[col]).groupby("group").agg(
            records=("churn", "size"),
            positives=("churn", "sum"),
            fp=("false_positive", "sum"),
            fn=("false_negative", "sum"),
            confident_errors=("confident_error", "sum"),
        ).to_csv(out / f"errors_{col}.csv")
    x = val[FIELDS]
    imp = permutation_importance(
        b["model"], x, val.churn, n_repeats=3, scoring="average_precision", random_state=CFG["seed"]
    )
    pd.DataFrame(
        dict(feature=FIELDS, ap_drop=imp.importances_mean, sd=imp.importances_std)
    ).sort_values("ap_drop", ascending=False).to_csv(out / "importance.csv", index=False)
    PartialDependenceDisplay.from_estimator(
        b["model"], x, ["tenure", "monthlycharges"], grid_resolution=20
    )
    save(out / "partial.png")
    sv = explain(b, x.sample(min(50, len(x)), random_state=CFG["seed"]))
    shap.plots.beeswarm(sv, show=False)
    save(out / "summary.png")
    shap.plots.waterfall(sv[0], show=False)
    save(out / "waterfall.png")
    shap.plots.scatter(sv[:, "tenure"], show=False)
    save(out / "dependence.png")


def save(path):
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")


if __name__ == "__main__":
    analyze()
