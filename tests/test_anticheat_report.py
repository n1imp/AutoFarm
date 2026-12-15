import json
import subprocess
import sys
from pathlib import Path

import pytest


def run_report(path: Path, rows: str) -> subprocess.CompletedProcess[str]:
    path.write_text(rows, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "autofarm.anticheat_report", str(path)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def test_report_uses_independent_class_denominators(tmp_path: Path) -> None:
    cases = [(True, True), (False, False), (False, False), (False, True), (True, False)]
    rows = "\n".join(
        json.dumps(
            {
                "case_id": str(index),
                "expected_alert": expected,
                "observed_alert": observed,
            }
        )
        for index, (expected, observed) in enumerate(cases)
    )
    result = run_report(tmp_path / "cases.jsonl", rows)
    assert result.returncode == 0, result.stderr
    expected = {
        "cases": 5,
        "true_positives": 1,
        "true_negatives": 2,
        "false_positives": 1,
        "false_negatives": 1,
        "false_positive_rate": 1 / 3,
        "false_negative_rate": 1 / 2,
    }
    assert result.stdout == json.dumps(expected, separators=(",", ":")) + "\n"


VALID = '{"case_id":"a","expected_alert":false,"observed_alert":false}'


def test_report_marks_rate_undefined_for_missing_class(tmp_path: Path) -> None:
    result = run_report(tmp_path / "cases.jsonl", VALID)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["false_negative_rate"] is None
    assert report["false_positive_rate"] == 0


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ("", "nenhum caso"),
        (VALID + "\n" + VALID, "linha 2: case_id duplicado"),
        (VALID.replace("false", "0", 1), "linha 1: rótulos devem ser booleanos"),
        ('{"case_id":"a","expected_alert":false}', "linha 1: campos esperados"),
        ("{", "linha 1: JSON inválido"),
    ],
)
def test_report_rejects_invalid_evidence(tmp_path: Path, rows: str, error: str) -> None:
    result = run_report(tmp_path / "cases.jsonl", rows)
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert error in result.stderr
