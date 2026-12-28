"""Run the example scripts as a user would and check the statuses they print."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[2] / "examples"


def run(script, *args):
    pytest.importorskip("tblite", reason="tblite is not installed")
    pytest.importorskip("openmm", reason="OpenMM is not installed")
    done = subprocess.run(
        [sys.executable, str(EXAMPLES / script), *map(str, args)],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert done.returncode == 0, done.stderr
    statuses = {"PASS", "FAIL", "ERROR", "SKIP", "INCONCLUSIVE"}
    return [w[0] for w in map(str.split, done.stdout.splitlines()) if w and w[0] in statuses]


def test_consistency():
    assert run("consistency.py") == ["PASS", "PASS", "FAIL", "FAIL", "ERROR"]


def test_scientific():
    harmonic = ["PASS", "PASS", "FAIL", "PASS", "PASS", "FAIL", "PASS", "PASS"]
    assert run("scientific.py") == harmonic + ["PASS"] * 4


def test_regression():
    assert run("regression.py") == ["PASS", "PASS", "PASS", "FAIL", "FAIL", "FAIL", "FAIL"]


def test_batch(tmp_path):
    expected = ["ERROR", "ERROR", "PASS", "SKIP", "INCONCLUSIVE", "FAIL"] + ["PASS"] * 4
    assert run("batch.py", tmp_path / "report.json") == expected
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in report["results"]] == expected
