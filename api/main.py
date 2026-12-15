"""RetainIQ local HTTP interface."""

from typing import Literal, Annotated
import pandas as pd
from fastapi import FastAPI, Body, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model
from retainiq.data import CAT, NUM
from retainiq.registry import release, read
from retainiq.service import predict, overview, load, InvalidAccount, validate_accounts
from retainiq.analytics import segments

app = FastAPI(title="RetainIQ", version="1.0")


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


Customer = create_model(
    "Customer",
    __base__=Account,
    **{k: (Literal[tuple(v)], ...) for k, v in CAT.items()},
    **{
        k: (
            int
            if k in ["seniorcitizen", "tenure"]
            else float | None
            if k == "totalcharges"
            else float,
            Field(ge=0, le=v),
        )
        for k, v in NUM.items()
    },
)


class Score(BaseModel):
    event_id: str
    model_version: str
    churn_probability: float
    risk_level: str
    prediction: int
    segment: str
    recommended_action: str
    contributions: dict[str, float]
    baseline: float | None


@app.exception_handler(FileNotFoundError)
async def unavailable(request, exc):
    return JSONResponse(
        status_code=503, content={"detail": "Model unavailable. Register and promote a release."}
    )


@app.get("/health")
def health() -> dict:
    folder = release()
    load(folder)
    return dict(status="ready", version=folder.name)


@app.get("/model/info")
def info() -> dict:
    folder = release()
    return {**read(folder / "run.json"), **read(folder / "selection.json")}


@app.get("/model/metrics")
def results() -> dict:
    return read(release() / "test.json")


@app.exception_handler(InvalidAccount)
async def invalid_account(request, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.post("/predict", response_model=Score)
@app.post("/explain", response_model=Score)
def single(customer: Customer):
    return predict(pd.DataFrame([customer.model_dump()]), details=True)[0]


@app.post("/predict/batch", response_model=list[Score])
def many(
    customers: Annotated[list[Customer], Body(min_length=1, max_length=1000)], explain: bool = False
):
    if explain and len(customers) > 20:
        raise HTTPException(422, "Limit explained batches to 20 accounts")
    return predict(pd.DataFrame([c.model_dump() for c in customers]), details=explain)


@app.post("/segment")
def segment(customer: Customer) -> dict:
    folder = release()
    frame = validate_accounts(pd.DataFrame([customer.model_dump()]))
    return dict(
        segment=str(segments(load(folder), frame)[0]),
        version=folder.name,
    )


@app.get("/analytics/overview")
def summary() -> dict:
    return overview(pd.read_csv(release() / "portfolio.csv"))


@app.get("/analytics/risk-distribution")
def distribution() -> dict:
    return pd.read_csv(release() / "portfolio.csv").risk.value_counts().to_dict()


@app.get("/monitoring/status")
def status() -> dict:
    from retainiq.monitor import status

    return status(release())
