"""Shared serving path for CLI, Streamlit and HTTP."""

from functools import lru_cache
import logging
import time
import uuid
from pathlib import Path
import joblib
import pandas as pd
from retainiq.analytics import portfolio, ACTIONS, LEVELS
from retainiq.data import validate, FIELDS
from retainiq.registry import release
from retainiq.explain import explain
from retainiq.database import record


class InvalidAccount(ValueError):
    """An account violates the input contract."""


def validate_accounts(frame: pd.DataFrame) -> pd.DataFrame:
    try:
        return validate(frame)
    except ValueError as exc:
        raise InvalidAccount(str(exc)) from exc


@lru_cache(maxsize=2)
def load(folder: Path):
    return joblib.load(folder / "bundle.joblib")


def predict(
    x: pd.DataFrame, details: bool = False, log: bool = True, folder: Path | None = None
) -> list[dict]:
    return _score(validate_accounts(x), folder or release(), details, log)


def _score(x: pd.DataFrame, folder: Path, details: bool, log: bool) -> list[dict]:
    b = load(folder)
    start = time.perf_counter()
    d = portfolio(b, x)
    elapsed = (time.perf_counter() - start) * 1000 / len(x)
    sv = explain(b, x) if details else None
    rows = []
    logs = []
    for i, row in enumerate(d.itertuples()):
        key = uuid.uuid4().hex
        factors = {}
        if details:
            factors = dict(sorted(zip(FIELDS, map(float, sv.values[i])), key=lambda a: -abs(a[1])))
        logs.append(
            dict(
                event_id=key,
                model_version=folder.name,
                probability=row.probability,
                risk=row.risk,
                latency_ms=elapsed,
            )
        )
        rows.append(
            dict(
                event_id=key,
                model_version=folder.name,
                churn_probability=row.probability,
                risk_level=row.risk,
                prediction=int(row.probability >= b["bands"][1]),
                segment=row.segment,
                recommended_action=ACTIONS[LEVELS.index(row.risk)],
                contributions=factors,
                baseline=float(sv.base_values[i]) if details else None,
            )
        )
    if log:
        record(logs)
    logging.getLogger(__name__).info(
        "version=%s count=%s scoring_ms_per_row=%.3f", folder.name, len(x), elapsed
    )
    return rows


def overview(d: pd.DataFrame) -> dict:
    return dict(
        customers=len(d),
        observed_churn=d.churn.mean(),
        average_tenure=d.tenure.mean(),
        monthly_charges=d.monthlycharges.sum(),
        illustrative_exposure=d.exposure.sum(),
        high_or_critical=int(d.risk.isin(LEVELS[2:]).sum()),
    )


def batch(data: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Validate blocks and subdivide only where the input contains errors."""
    valid = []
    errors = []

    def collect(block, line):
        try:
            valid.append((line, validate(block)))
        except ValueError as e:
            if len(block) <= 1:
                errors.append({"line": line, "error": str(e)})
                return
            mid = len(block) // 2
            collect(block.iloc[:mid], line)
            collect(block.iloc[mid:], line + mid)

    if set(data) != set(FIELDS):
        raise ValueError(f"Check CSV headers: {set(data) ^ set(FIELDS)}")
    collect(data, 2)
    if not valid:
        return pd.DataFrame(), errors
    result = pd.DataFrame(_score(pd.concat([v for _, v in valid]), folder, details=False, log=True))
    result["line"] = [i for start, frame in valid for i in range(start, start + len(frame))]
    return result.drop(columns=["baseline", "contributions"]).sort_values(
        "churn_probability", ascending=False
    ), errors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Score accounts and export rows in descending risk order."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose an output file distinct from the input")
    frame, errors = batch(pd.read_csv(args.source), release())
    for error in errors:
        logging.warning("Line %d skipped: %s", error["line"], error["error"])
    if frame.empty:
        parser.error("No valid records to export")
    frame.to_csv(args.output, index=False)
