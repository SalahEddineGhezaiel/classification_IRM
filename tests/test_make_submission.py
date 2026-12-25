from pathlib import Path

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
