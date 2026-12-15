"""Evaluation and operating policy."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import metrics as m
from sklearn.calibration import calibration_curve
from retainiq.data import CFG


def metrics(y, p, t=0.5):
    pred = p >= t
    tn, fp, fn, tp = m.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return dict(
        accuracy=m.accuracy_score(y, pred),
        precision=m.precision_score(y, pred, zero_division=0),
        recall=m.recall_score(y, pred, zero_division=0),
        f1=m.f1_score(y, pred, zero_division=0),
        auc=m.roc_auc_score(y, p) if len(np.unique(y)) == 2 else None,
        ap=m.average_precision_score(y, p) if sum(y) else 0,
        brier=m.brier_score_loss(y, p),
        logloss=m.log_loss(y, p, labels=[0, 1]),
        specificity=tn / max(1, tn + fp),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def policy(y, p):
    rows = []
    for t in np.arange(1, 100) / 100:
        d = metrics(y, p, t)
        rows.append(
            dict(
                threshold=t,
                share=(p >= t).mean(),
                cost=d["fn"] * CFG["miss_cost"] + d["fp"] * CFG["false_alarm_cost"],
                **d,
            )
        )
    df = pd.DataFrame(rows)
    feasible = df[df.share <= CFG["capacity"]]
    t = CFG["threshold"]
    if t is None:
        if feasible.empty:
            raise ValueError("No feasible capacity threshold")
        t = float(feasible.sort_values(["cost", "share"]).iloc[0].threshold)
    if not 0 < t < 1:
        raise ValueError("Threshold outside (0,1)")
    return [t / 2, t, (1 + t) / 2], df


def report(y, p, raw, t, folder):
    result = metrics(y, p, t)
    rng = np.random.default_rng(CFG["seed"])
    auc = []
    for _ in range(300):
        idx = rng.choice(len(y), len(y))
        if len(np.unique(y[idx])) > 1:
            auc.append(m.roc_auc_score(y[idx], p[idx]))
    result["auc_interval"] = np.quantile(auc, [0.025, 0.975]).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    a, b, c, d, e, f = axes.flat
    for name, s in [("Original", raw), ("Sigmoid", p)]:
        m.RocCurveDisplay.from_predictions(y, s, ax=a, name=name)
        m.PrecisionRecallDisplay.from_predictions(y, s, ax=b, name=name)
        observed, average = calibration_curve(y, s, n_bins=8, strategy="quantile")
        c.plot(average, observed, "o-", label=name)
    c.plot([0, 1], [0, 1], "k--")
    c.set(title="Calibration", xlabel="Score", ylabel="Observed")
    c.legend()
    m.ConfusionMatrixDisplay.from_predictions(y, p >= t, ax=d, colorbar=False)
    gain = y[np.argsort(-p)].cumsum() / sum(y)
    share = np.arange(1, len(y) + 1) / len(y)
    e.plot(share, gain)
    e.plot(share, share, "k--")
    e.set(title="Gains", xlabel="Fraction contacted", ylabel="Churn captured")
    f.plot(share, gain / share)
    f.set(title="Lift", xlabel="Fraction contacted", ylabel="Relative yield")
    fig.tight_layout()
    fig.savefig(folder / "evaluation.png")
    plt.close(fig)
    return result
