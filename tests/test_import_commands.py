"""Unit tests for scripts/import_commands.py (consent gate, PII rejection, JSONL schema)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from import_commands import detect_pii_reason, import_commands_csv  # noqa: E402


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["writer_id", "scenario_id", "text"])
        w.writeheader()
        w.writerows(rows)
    return path


def test_import_commands_requires_consent_flag(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "cmds.csv",
        [{"writer_id": "w_001", "scenario_id": "sc_01", "text": "go safely to goal"}],
    )
    out_jsonl = tmp_path / "commands.jsonl"
    with pytest.raises(ValueError, match="consent-confirmed"):
        import_commands_csv(csv_path, output_jsonl=out_jsonl, consent_confirmed=False)
    assert not out_jsonl.exists()

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "import_commands.py"), str(csv_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "consent-confirmed" in proc.stderr


def test_import_commands_rejects_pii_and_writes_valid_rows(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "mixed.csv",
        [
            {"writer_id": "w_001", "scenario_id": "sc_01", "text": "reach the goal safely"},
            {
                "writer_id": "w_002",
                "scenario_id": "sc_02",
                "text": "contact alice@example.com for details",
            },
            {
                "writer_id": "w_003",
                "scenario_id": "sc_03",
                "text": "call +1 (555) 234-5678 before running",
            },
            {
                "writer_id": "w_004",
                "scenario_id": "sc_04",
                "text": "see https://example.org/help",
            },
            {
                "writer_id": "bad id!",
                "scenario_id": "sc_05",
                "text": "grab key and open door",
            },
            {
                "writer_id": "w_005",
                "scenario_id": "unknown_99",
                "text": "grab key and open door",
            },
            {
                "writer_id": "w_006",
                "scenario_id": "sc_05",
                "text": "pick up the key, unlock door, reach exit",
            },
        ],
    )
    out_jsonl = tmp_path / "commands.jsonl"
    stats = import_commands_csv(csv_path, output_jsonl=out_jsonl, consent_confirmed=True)
    assert stats["n_accepted"] == 2
    assert stats["n_rejected"] == 5
    assert stats["rejected_reasons"] == {
        "contains_email": 1,
        "contains_phone": 1,
        "contains_url": 1,
        "invalid_writer_id": 1,
        "unknown_scenario_id": 1,
    }

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert {ln["writer_id"] for ln in lines} == {"w_001", "w_006"}
    assert all(ln["consent"] is True and ln["source"] == "csv_import" for ln in lines)
    raw = out_jsonl.read_text(encoding="utf-8")
    assert "alice@example.com" not in raw
    assert "234-5678" not in raw
    assert "example.org" not in raw


def test_detect_pii_reason_handles_short_numbers() -> None:
    assert detect_pii_reason("reach the goal in 10 steps") is None
    assert detect_pii_reason("visit www.test.com") == "contains_url"
    assert detect_pii_reason("my mail is a@b.co") == "contains_email"
    assert detect_pii_reason("text 9876543210") == "contains_phone"
