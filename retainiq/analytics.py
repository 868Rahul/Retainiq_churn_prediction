"""Segmentation and illustrative intervention scenarios."""

from decimal import Decimal
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from retainiq.data import engineer, CFG

LEVELS = ["Low", "Medium", "High", "Critical"]
ACTIONS = [
    "Maintain regular service",
    "Check onboarding and usage",
    "Review plan fit and support needs",
    "Prioritize personal service review",
]


def risk(p, bands):
    return LEVELS[np.searchsorted(bands, p, side="right")]


def behavior(x):
    return engineer(x)[["tenure", "monthlycharges", "services", "commitment", "automatic"]]


def cluster(x):
    seed = CFG["seed"]
    scaler = StandardScaler()
    z = scaler.fit_transform(behavior(x))
    rows = []
    models = {}
    for k in range(2, 7):
        model = KMeans(k, n_init=10, random_state=seed).fit(z)
        alt = KMeans(k, n_init=5, random_state=seed + 1).fit(z)
        rows.append(
            dict(
                k=k,
                inertia=model.inertia_,
                silhouette=silhouette_score(
                    z, model.labels_, sample_size=min(len(z), 1200), random_state=seed
                ),
                db=davies_bouldin_score(z, model.labels_),
                stability=adjusted_rand_score(model.labels_, alt.labels_),
            )
        )
        models[k] = model
    table = pd.DataFrame(rows)
    chosen = models[table.sort_values("silhouette").iloc[-1].k]
    names = [
        f"{i + 1} · {months:.0f} mo / ${bill:.0f} avg"
        for i, (months, bill, *_) in enumerate(scaler.inverse_transform(chosen.cluster_centers_))
    ]
    return make_pipeline(scaler, chosen), names, make_pipeline(scaler, PCA(2).fit(z)), table


def segments(bundle, x):
    return np.array(bundle["names"])[bundle["cluster"].predict(behavior(x))]


def portfolio(bundle, x):
    d = x.copy()
    d["probability"] = bundle["model"].predict_proba(x)[:, 1]
    d["segment"] = segments(bundle, x)
    d["risk"] = [risk(p, bundle["bands"]) for p in d.probability]
    d["exposure"] = d.monthlycharges * d.probability
    return d


def campaign(
    d: pd.DataFrame, budget: float, contact: float, discount: float, success: float, capacity: int
) -> tuple[pd.DataFrame, dict]:
    """Pay a flat incentive and contact cost on every chosen account."""
    if min(budget, discount, capacity) < 0 or contact <= 0 or not 0 <= success <= 1:
        raise ValueError("Invalid campaign inputs")
    unit = Decimal(str(contact)) + Decimal(str(discount))
    cost = float(unit)
    n = min(int(Decimal(str(budget)) // unit), int(capacity))
    ranked = d.assign(retained=d.exposure * success).sort_values("exposure", ascending=False)
    selected = ranked[ranked.retained > cost].head(n)
    spent = float(len(selected) * unit)
    gross = selected.retained.sum()
    return selected, dict(
        contacts=len(selected),
        cost=spent,
        retained=gross,
        net=gross - spent,
        roi=(gross - spent) / spent if spent else None,
    )
