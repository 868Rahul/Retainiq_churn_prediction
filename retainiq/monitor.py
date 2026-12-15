"""Distribution diagnostics for supplied snapshots or explicit simulations."""

from datetime import datetime, timezone
import argparse
import pandas as pd
from scipy.stats import ks_2samp
from retainiq.data import FIELDS, CAT, CFG, validate, write
from retainiq.registry import release, HOME, read
from retainiq.database import history
from retainiq.service import load
from retainiq.evaluation import metrics


def drift(ref, current):
    rows = []
    for k in ref:
        a, b = ref[k], current[k]
        missing = float(b.isna().mean())
        unexpected = 0
        if k in CAT:
            unexpected = int((~b.isin(CAT[k]) & b.notna()).sum())
            distance = (
                a.value_counts(normalize=True)
                .sub(b.value_counts(normalize=True), fill_value=0)
                .abs()
                .sum()
                / 2
            )
        else:
            b = pd.to_numeric(b, errors="coerce")
            missing = float(b.isna().mean())
            distance = ks_2samp(a.dropna(), b.dropna()).statistic if b.notna().any() else 1.0
        rows.append(
            dict(
                feature=k,
                distance=float(distance),
                reference_missing=float(a.isna().mean()),
                missing=missing,
                unexpected=unexpected,
                flag=bool(
                    distance >= CFG["drift_limit"]
                    or abs(a.isna().mean() - missing) >= 0.05
                    or unexpected
                ),
            )
        )
    return rows


def generate(folder, csv=None):
    ref = pd.read_pickle(folder / "reference.pkl")
    if csv:
        current = pd.read_csv(csv)[FIELDS]
        source = "Supplied snapshot"
    else:
        source = "SIMULATION"
        current = ref.sample(frac=0.4, random_state=CFG["seed"]).copy()
        current.monthlycharges *= 1.35
        current.loc[current.index[::4], "totalcharges"] = None
        current.loc[current.index[::3], "contract"] = "Month-to-month"
    if current.empty:
        raise ValueError("Empty snapshot")
    model = load(folder)["model"]
    rows = drift(ref, current)
    try:
        valid = validate(current)
        rows += drift(
            pd.DataFrame({"prediction": model.predict_proba(ref)[:, 1]}),
            pd.DataFrame({"prediction": model.predict_proba(valid)[:, 1]}),
        )
        issue = None
    except ValueError as exc:
        issue = str(exc)
    now = datetime.now(timezone.utc)
    result = dict(
        source=source,
        time=now.isoformat(),
        version=folder.name,
        quality_error=issue,
        rows=len(current),
        features=rows,
        flagged=sum(r["flag"] for r in rows),
    )
    path = HOME / "monitoring" / folder.name / now.strftime("%Y%m%dT%H%M%S%f")
    write(path.with_suffix(".json"), result)
    path.with_suffix(".html").write_text(
        f"<h1>{source} | v{folder.name}</h1><p>{now.isoformat()}</p>"
        + pd.DataFrame([dict(validation=issue or "Passed")]).to_html(index=False)
        + pd.DataFrame(rows).to_html(index=False),
        encoding="utf8",
    )
    print(path, result["flagged"])


def status(folder, logs: pd.DataFrame | None = None) -> dict:
    if logs is None:
        logs = history(folder.name)
    labeled = logs.dropna(subset=["outcome"])
    reports = sorted((HOME / "monitoring" / folder.name).glob("*.json"), reverse=True)
    return dict(
        version=folder.name,
        reference=len(pd.read_pickle(folder / "reference.pkl")),
        events=len(logs),
        mean_ms=float(logs.latency_ms.mean()) if len(logs) else None,
        labeled=len(labeled),
        performance=metrics(
            labeled.outcome.to_numpy(int), labeled.probability.to_numpy(), load(folder)["bands"][1]
        )
        if len(labeled)
        else None,
        reports=[read(f) for f in reports[:10]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--simulate", action="store_true")
    group.add_argument("--csv")
    generate(release(), parser.parse_args().csv)
