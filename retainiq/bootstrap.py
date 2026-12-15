"""Initialize a fresh local demo only. Never replace a release."""

from pathlib import Path
from retainiq.data import ROOT
from retainiq.database import initialize
from retainiq.retrain import run_pipeline
from retainiq.registry import active, register, switch


def bootstrap() -> None:
    initialize()
    if not active():
        run_pipeline(Path("data"), ROOT)
        switch(register())


if __name__ == "__main__":
    bootstrap()
