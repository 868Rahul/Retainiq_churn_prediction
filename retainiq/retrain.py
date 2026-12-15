"""Rebuild from a labeled source pair in an isolated workspace. Never promote here."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys


def rebuild(folder: Path, register: bool = False) -> Path:
    destination = (
        Path("reports") / "refresh" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    )
    destination.mkdir(parents=True, exist_ok=False)
    run_pipeline(folder, destination, register)
    return destination


def run_pipeline(folder: Path, destination: Path, register: bool = False) -> None:
    """Run each stage in a fresh process and stop on the first failed stage."""
    env = {**os.environ, "RETAINIQ_REPORTS": str(destination)}
    commands = [["data", str(folder)], ["eda"], ["train"], ["train", "evaluate"], ["analyze"]]
    if register:
        commands.append(["registry", "register"])
    for stage, *args in commands:
        subprocess.run([sys.executable, "-m", f"retainiq.{stage}", *args], check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    print("Candidate workspace", rebuild(args.folder, args.register))
