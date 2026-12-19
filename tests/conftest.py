"""Tests run on the fake dataset. Build it (and its simulated review and split) if missing."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def fake_data():
    steps = [("data/fake/truth.csv", "src.make_fake_data", []),
             ("data/fake/scores.csv", "src.select_slices", ["--data", "fake"]),
             ("data/fake/patient_split.csv", "src.split", ["--data", "fake", "--freeze"]),
             ("data/fake/selection.csv", "src.review", ["--data", "fake", "--simulate"]),
             ("data/fake/splits.csv", "src.split", ["--data", "fake"])]
    for output, module, args in steps:
        if not (ROOT / output).exists():
            subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)
