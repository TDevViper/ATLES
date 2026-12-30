"""Delete all locally collected human commands and digital sketches from data/collected/."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "data" / "collected"


def delete_collected_data(
    target_dir: Path = DEFAULT_DIR, *, dry_run: bool = False
) -> dict[str, int]:
    """Delete all files inside `target_dir` and return file/byte counts."""
    if not target_dir.exists():
        return {"files_deleted": 0, "bytes_deleted": 0}
    files = [p for p in target_dir.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    if not dry_run:
        shutil.rmtree(target_dir)
    return {"files_deleted": len(files), "bytes_deleted": total_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete local /collect data.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stats = delete_collected_data(args.dir, dry_run=args.dry_run)
    prefix = "[DRY-RUN] Would delete" if args.dry_run else "Deleted"
    print(f"{prefix} {stats['files_deleted']} files ({stats['bytes_deleted']} bytes) in {args.dir}")


if __name__ == "__main__":
    main()
