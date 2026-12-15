"""Store scores and feedback without account details."""

import os
from functools import lru_cache
from sqlalchemy.engine import Engine
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    MetaData,
    Table,
    create_engine,
    select,
    update,
)
from retainiq.registry import HOME
import pandas as pd

HOME.mkdir(exist_ok=True, parents=True)
engine = create_engine(
    os.getenv("DATABASE_URL", f"sqlite:///{HOME.as_posix()}/events.db"), pool_pre_ping=True
)
meta = MetaData()
events = Table(
    "prediction_logs",
    meta,
    Column("event_id", String(32), primary_key=True),
    Column("created", DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
    Column("model_version", String(32)),
    Column("probability", Float),
    Column("risk", String(16)),
    Column("latency_ms", Float),
    Column("outcome", Integer),
)


@lru_cache(maxsize=1)
def _initialize(connection: Engine) -> None:
    meta.create_all(connection)


def initialize() -> None:
    """Create tables once for each configured engine."""
    _initialize(engine)


def record(rows: list[dict]) -> None:
    initialize()
    with engine.begin() as db:
        db.execute(events.insert(), rows)


def history(version: str) -> pd.DataFrame:
    initialize()
    with engine.connect() as db:
        return pd.read_sql(
            select(events)
            .where(events.c.model_version == version)
            .order_by(events.c.created.desc())
            .limit(5000),
            db,
        )


def feedback(key: str, value: int) -> None:
    initialize()
    if value not in (0, 1):
        raise ValueError("Expected binary label")
    with engine.begin() as db:
        result = db.execute(update(events).where(events.c.event_id == key).values(outcome=value))
        if not result.rowcount:
            raise ValueError("Unknown prediction")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Initialize storage or record an observed outcome."
    )
    parser.add_argument("event_id", nargs="?")
    parser.add_argument("outcome", nargs="?", type=int, choices=(0, 1))
    args = parser.parse_args()
    if (args.event_id is None) != (args.outcome is None):
        parser.error("Supply both event_id and outcome")
    initialize()
    if args.event_id:
        feedback(args.event_id, args.outcome)
