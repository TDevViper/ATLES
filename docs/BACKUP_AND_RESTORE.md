# Backup and Restore

Uncommitted/gitignored model checkpoints and generated data splits live outside Git history. Before merging `colab-train` into `main`, a verified backup archive was created outside the repository under `~/atlas_backup/`.

## Archive Details

- **Archive path:** `~/atlas_backup/atlas_artifacts_20261230.tar.gz`
- **Size:** `191,492,672` bytes (`182.62 MB`)
- **Files archived:** `269`
- **Archive SHA-256:** `bf44d014a5a158a14a5a0b2b245314c88f1d05d3a098d8a90e5bece6e3fe3074`
- **Checksum file:** `~/atlas_backup/atlas_artifacts_20261230.tar.gz.sha256`
- **Contents + per-file SHA-256 list:** `~/atlas_backup/atlas_artifacts_20261230.contents_sha256.txt`

### Included paths
- `checkpoints/`
- `checkpoints_colab/`
- `data/generated/` (including `splits_v1`, `splits_v2`, `demos_astar_v1`, `demos_astar_v2`, `val_b`, `test_v2.json`, `layout_hashes_all_splits.json`, `checkpoint_manifest.json`)
- `data/real_drawings_templates/`

### Explicitly excluded
- `data/collected/` (local anonymous user submissions, parse logs, and override logs are **never** included in this backup).

## Verify Backup Integrity

```bash
cd ~/atlas_backup
shasum -a 256 -c atlas_artifacts_20261230.tar.gz.sha256
```

Expected output: `atlas_artifacts_20261230.tar.gz: OK`.

## Restore into a Fresh Checkout

```bash
# 1. Verify archive checksum first
(cd ~/atlas_backup && shasum -a 256 -c atlas_artifacts_20261230.tar.gz.sha256)

# 2. Extract into the repository root (overwrites matching paths only)
cd <path-to-ATLAS>
tar -xzf ~/atlas_backup/atlas_artifacts_20261230.tar.gz -C .

# 3. Verify all 13 tracked manifests, ruff lint, and full pytest suite
bash scripts/verify_all.sh
```

Expected final summary from `scripts/verify_all.sh`: `13/13 manifests PASS, 176/176 file hashes OK`, `ruff: PASS`, `pytest: PASS`, `OVERALL: PASS`.

> **Note:** `test_v2` remains **spent** (`reports/final_eval_test_v2/final_eval.lock` exists). Restoring `data/generated/splits_v2/test_v2.json` is strictly for archival integrity—do not re-evaluate models on it.
