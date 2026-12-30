#!/usr/bin/env bash
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
  RUFF=".venv/bin/ruff"
  PYTEST=".venv/bin/pytest"
else
  PY="python3"
  RUFF="ruff"
  PYTEST="pytest"
fi

MANIFEST_RC=0
RUFF_RC=0
PYTEST_RC=0

echo "=== [1/3] SHA-256 MANIFEST VERIFICATION ==="
"$PY" - <<'PY' || MANIFEST_RC=$?
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(".").resolve()
tracked = subprocess.check_output(
    ["git", "ls-files", "*manifest*.json"], text=True
).splitlines()
manifests = sorted(Path(p) for p in tracked if p.strip())

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def iter_hash_entries(obj: object, prefix: str = ""):
    if isinstance(obj, dict):
        if "sha256" in obj and isinstance(obj["sha256"], str) and prefix:
            yield prefix, obj["sha256"]
            return
        for k, v in obj.items():
            if isinstance(v, dict):
                yield from iter_hash_entries(v, k)

total_manifests = 0
failed_manifests = 0
total_files = 0
failed_files = 0

for mp in manifests:
    total_manifests += 1
    data = json.loads(mp.read_text(encoding="utf-8"))
    entries = list(iter_hash_entries(data))
    base_dir = mp.parent if mp.parts[0] == "checkpoints_colab" else root
    ok = 0
    errs = []
    for rel, expected in entries:
        target = base_dir / rel
        if not target.exists():
            errs.append(f"MISSING {target}")
            continue
        actual = sha256_file(target)
        if actual != expected:
            errs.append(f"MISMATCH {target}: got {actual[:12]} expected {expected[:12]}")
            continue
        ok += 1
    total_files += len(entries)
    failed_files += len(errs)
    status = "PASS" if (entries and not errs) else "FAIL"
    if status == "FAIL":
        failed_manifests += 1
    print(f"  [{status}] {mp.as_posix()} ({ok}/{len(entries)} files)")
    for e in errs:
        print(f"         -> {e}")

print(
    f"Manifest total: {total_manifests - failed_manifests}/{total_manifests} manifests PASS, "
    f"{total_files - failed_files}/{total_files} file hashes OK"
)
if failed_manifests > 0 or total_manifests == 0:
    sys.exit(1)
PY

echo ""
echo "=== [2/3] RUFF LINT ==="
"$RUFF" check src experiments tests scripts || RUFF_RC=$?

echo ""
echo "=== [3/3] FULL PYTEST SUITE ==="
"$PYTEST" || PYTEST_RC=$?

echo ""
echo "=== VERIFY_ALL SUMMARY ==="
[ "$MANIFEST_RC" -eq 0 ] && echo "  manifests : PASS" || echo "  manifests : FAIL (exit $MANIFEST_RC)"
[ "$RUFF_RC" -eq 0 ]     && echo "  ruff      : PASS" || echo "  ruff      : FAIL (exit $RUFF_RC)"
[ "$PYTEST_RC" -eq 0 ]   && echo "  pytest    : PASS" || echo "  pytest    : FAIL (exit $PYTEST_RC)"

if [ "$MANIFEST_RC" -ne 0 ] || [ "$RUFF_RC" -ne 0 ] || [ "$PYTEST_RC" -ne 0 ]; then
  echo "OVERALL: FAIL"
  exit 1
fi
echo "OVERALL: PASS"
exit 0
