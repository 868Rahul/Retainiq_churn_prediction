"""Permutation SHAP on the actual sigmoid probability, using numeric category codes only for masking."""

import numpy as np
import pandas as pd
from retainiq.data import CAT, FIELDS, CFG


def explain(b, x, repeats=3):
    import shap

    def encode(d):
        a = d[FIELDS].copy()
        for k, choices in CAT.items():
            a[k] = a[k].map(dict(zip(choices, range(len(choices)))))
        return a.astype(float)

    def predict(z):
        d = pd.DataFrame(z, columns=FIELDS)
        for k, choices in CAT.items():
            d[k] = d[k].map(dict(enumerate(choices)))
        return b["model"].predict_proba(d)[:, 1]

    explainer = shap.Explainer(
        predict, encode(b["background"]), algorithm="permutation", seed=CFG["seed"]
    )
    values = explainer(
        encode(x), max_evals=(2 * len(FIELDS) + 1) * repeats, batch_size=128, silent=True
    )
    np.testing.assert_allclose(
        values.base_values + values.values.sum(axis=1), predict(encode(x)), atol=1e-6
    )
    return values
