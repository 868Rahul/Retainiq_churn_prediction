"""Training-only descriptive analysis."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, binomtest
from retainiq.data import ROOT, split, engineer, NUM, CAT


def explore(d):
    folder = ROOT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    x = engineer(d).assign(
        bundle=d.internetservice + " / " + d.techsupport,
        months=pd.cut(d.tenure, [-1, 6, 12, 24, 48, np.inf]),
    )
    nums = x[list(NUM) + ["services", "unit_charge", "churn"]]
    nums.hist(figsize=(12, 8), bins=20)
    plt.tight_layout()
    plt.savefig(folder / "distributions.png")
    plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    x.isna().sum().plot.barh(ax=ax[0], title="Missing records")
    sns.heatmap(nums.corr(), annot=True, fmt=".2f", ax=ax[1], cmap="vlag", center=0)
    fig.tight_layout()
    fig.savefig(folder / "quality.png")
    plt.close(fig)
    q, r = nums.quantile(0.25), nums.quantile(0.75)
    nums.describe().T.assign(
        iqr_flags=((nums < q - 1.5 * (r - q)) | (nums > r + 1.5 * (r - q))).sum()
    ).to_csv(folder / "numeric.csv")
    rows = []
    for k in [*CAT, "seniorcitizen", "months", "bundle", "services"]:
        table = pd.crosstab(x[k], x.churn)
        chi, p, *_ = chi2_contingency(table, correction=False)
        for category, (no, yes) in table.iterrows():
            n = int(no + yes)
            lo, hi = binomtest(int(yes), n).proportion_ci(method="wilson")
            rows.append([k, str(category), n, yes / n, lo, hi, p, np.sqrt(chi / len(x))])
    stats = pd.DataFrame(rows, columns="feature group count rate low high p cramer_v".split())
    stats.to_csv(folder / "groups.csv", index=False)
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    for ax, k in zip(
        axes.flat, ["months", "contract", "internetservice", "paymentmethod", "bundle", "services"]
    ):
        stats[stats.feature == k].plot.barh(
            x="group", y="rate", ax=ax, title=k, xlim=(0, 1), legend=False
        )
    fig.tight_layout()
    fig.savefig(folder / "churn.png")
    plt.close(fig)


if __name__ == "__main__":
    explore(split(pd.read_pickle(ROOT / "validated.pkl"))[0])
