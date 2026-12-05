import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_ruff_bug_class_rules_pass():
    """Rules live in pyproject.toml [tool.ruff.lint]; same command locally and in CI."""
    if shutil.which("ruff") is None:
        pytest.skip("ruff not installed (pip install -e '.[dev]')")
    r = subprocess.run(
        ["ruff", "check", "--no-cache", str(ROOT)], capture_output=True, text=True, cwd=ROOT
    )
    assert r.returncode == 0, "ruff check . failed:\n" + r.stdout + r.stderr
