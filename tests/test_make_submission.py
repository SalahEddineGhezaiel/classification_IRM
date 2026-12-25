from pathlib import Path
from types import SimpleNamespace

import pytest

from src.make_submission import PRIVATE, package_files


@pytest.mark.skipif(not Path(".git").exists(), reason="the zip itself is not a git repository")
def test_only_the_listed_private_files_are_submitted():
    targets = set(package_files().values())
    assert {"app.py", "README.md", "requirements.txt", "configs/e2_resnet18_frozen.yaml"} <= targets
    others = targets - set(PRIVATE.values())
    forbidden = ("data/", "models/", "outputs/private/", "report/private/", "mlflow.db", ".venv/",
                 ".git/", ".claude/", "CLAUDE.md", "submission/")
    assert not [f for f in others if f.startswith(forbidden)]


def test_oral_notes_are_never_submitted(monkeypatch):
    # Even if the file were tracked by git by mistake.
    listing = SimpleNamespace(stdout="app.py\0docs/oral_notes.md\0")
    monkeypatch.setattr("src.make_submission.subprocess.run", lambda *a, **k: listing)
    files = package_files()
    assert "app.py" in files
    assert "docs/oral_notes.md" not in {*files, *files.values()}
