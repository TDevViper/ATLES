"""Import anonymous human commands from CSV into the same local JSONL used by /collect.

Required CSV columns: writer_id, scenario_id, text
Privacy & consent rules:
  - Refuses to run unless --consent-confirmed is passed.
  - Rejects rows containing emails, phone numbers, or URLs (never writes or echoes PII).
  - Validates anonymous writer_id pattern and known scenario_id.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from atlas.api.scenarios import COLLECT_SCENARIOS

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "data" / "collected" / "commands.jsonl"
WRITER_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,40}$")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-().]{6,}\d)(?!\w)")


def detect_pii_reason(text: str) -> str | None:
    """Return a privacy rejection tag if text appears to contain email, URL, or phone."""
    if EMAIL_RE.search(text):
        return "contains_email"
    if URL_RE.search(text):
        return "contains_url"
    for match in PHONE_RE.finditer(text):
        digits = sum(ch.isdigit() for ch in match.group(0))
        if digits >= 7:
            return "contains_phone"
    return None


def import_commands_csv(
    csv_path: Path,
    *,
    output_jsonl: Path = DEFAULT_OUTPUT,
    consent_confirmed: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    """Validate and import rows from `csv_path` into `output_jsonl`."""
    if not consent_confirmed:
        raise ValueError("Refusing to import: --consent-confirmed flag is required.")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    valid_scenarios = {s["id"] for s in COLLECT_SCENARIOS}
    accepted: list[dict[str, object]] = []
    rejected_reasons: dict[str, int] = {}

    def _reject(reason: str) -> None:
        rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"writer_id", "scenario_id", "text"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns: {sorted(required)}")

        for row in reader:
            writer_id = (row.get("writer_id") or "").strip()
            scenario_id = (row.get("scenario_id") or "").strip()
            text = (row.get("text") or "").strip()

            if not WRITER_ID_RE.match(writer_id):
                _reject("invalid_writer_id")
                continue
            if scenario_id not in valid_scenarios:
                _reject("unknown_scenario_id")
                continue
            if len(text) < 2 or len(text) > 500:
                _reject("invalid_text_length")
                continue
            pii = detect_pii_reason(text)
            if pii is not None:
                _reject(pii)
                continue

            accepted.append(
                {
                    "writer_id": writer_id,
                    "scenario_id": scenario_id,
                    "text": text,
                    "consent": True,
                    "source": "csv_import",
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                }
            )

    if accepted and not dry_run:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("a", encoding="utf-8") as out:
            for rec in accepted:
                out.write(json.dumps(rec) + "\n")

    return {
        "n_accepted": len(accepted),
        "n_rejected": int(sum(rejected_reasons.values())),
        "rejected_reasons": rejected_reasons,
        "output_jsonl": str(output_jsonl),
        "dry_run": dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Import anonymous human commands CSV to JSONL.")
    parser.add_argument("csv_path", type=Path, help="Input CSV with writer_id,scenario_id,text")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--consent-confirmed",
        action="store_true",
        help="Required confirmation that every writer consented to anonymous local storage.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        stats = import_commands_csv(
            args.csv_path,
            output_jsonl=args.output,
            consent_confirmed=args.consent_confirmed,
            dry_run=args.dry_run,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
