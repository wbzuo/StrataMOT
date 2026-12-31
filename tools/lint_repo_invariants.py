#!/usr/bin/env python3
"""Mechanically enforce StrataMOT repository hygiene and research invariants.

Checks:
  1. Root directory hygiene (no unexpected ad hoc scripts, logs, or blobs in repo root).
  2. Artifact / size guard (no tracked checkpoints, logs, zips, or >1 MiB blobs).
  3. Model invariants (AST check: zero BatchNorm and zero external ReID imports in models/stratamot/).
  4. Config hygiene (valid YAML, relative ./outputs/ OUTPUTS_DIR, never INFERENCE_SPLIT: test when EPOCHS > 0,
     existing SUPER_CONFIG_PATH, frozen P0 spatial/aux zeros on all StrataMOT configs).
  5. Runtime compatibility guards (TrackEval uses sys.executable; transforms support make_params).
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_ROOT_FILES = {
    ".gitignore",
    "LICENSE",
    "README.md",
    "runtime_option.py",
    "submit_and_evaluate.py",
    "train.py",
}

FORBIDDEN_ARTIFACT_EXTS = {".pth", ".pt", ".ckpt", ".onnx", ".log", ".zip", ".tar", ".gz", ".jsonl"}
FORBIDDEN_REID_MODULES = {"fastreid", "torchreid", "osnet", "timm", "deep_sort", "strongsort"}
FORBIDDEN_BN_NAMES = {"BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm", "batch_norm"}
MAX_TRACKED_FILE_BYTES = 1_048_576  # 1 MiB


def check_root_hygiene(root: Path) -> list[str]:
    errors = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
            continue
        if entry.name not in ALLOWED_ROOT_FILES:
            errors.append(f"[root_hygiene] Unexpected file in repository root: '{entry.name}'.")
    return errors


def check_tracked_artifacts(root: Path) -> list[str]:
    errors = []
    try:
        out = subprocess.check_output(["git", "ls-files"], cwd=root, text=True)
    except Exception:
        return errors
    for rel in out.splitlines():
        p = root / rel
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix.lower() in FORBIDDEN_ARTIFACT_EXTS:
            errors.append(f"[artifact_guard] Tracked artifact/log/weight file in git: '{rel}'")
            continue
        size = p.stat().st_size
        if size > MAX_TRACKED_FILE_BYTES and not rel.startswith("TrackEval/"):
            errors.append(f"[artifact_guard] Tracked file exceeds 1 MiB ({size:,}B): '{rel}'")
    return errors


def check_model_ast_invariants(root: Path) -> list[str]:
    errors = []
    d = root / "models" / "stratamot"
    if not d.is_dir():
        return errors
    for py in sorted(d.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        rel = py.relative_to(root)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0].lower() in FORBIDDEN_REID_MODULES:
                        errors.append(f"[no_external_reid] Forbidden import '{alias.name}' in {rel}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0].lower() in FORBIDDEN_REID_MODULES:
                    errors.append(f"[no_external_reid] Forbidden import from '{node.module}' in {rel}:{node.lineno}")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_BN_NAMES:
                errors.append(f"[no_batchnorm] Forbidden '{node.attr}' in {rel}:{node.lineno}")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_BN_NAMES:
                errors.append(f"[no_batchnorm] Forbidden '{node.id}' in {rel}:{node.lineno}")
    return errors


def _load_merged_config(root: Path, path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sup = data.get("SUPER_CONFIG_PATH")
    if isinstance(sup, str) and sup.strip():
        sup_path = Path(sup.strip())
        resolved = sup_path if sup_path.is_absolute() else (root / sup_path)
        if resolved.is_file():
            base = _load_merged_config(root, resolved)
            base.update(data)
            return base
    return data


def check_config_hygiene(root: Path) -> list[str]:
    errors = []
    cfg_dir = root / "configs" / "stratamot"
    if not cfg_dir.is_dir():
        return errors
    for path in sorted(cfg_dir.rglob("*.yaml")):
        rel = path.relative_to(root)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            errors.append(f"[config_hygiene] Invalid YAML in {rel}: {exc}")
            continue
        if not isinstance(raw, dict):
            continue
        sup = raw.get("SUPER_CONFIG_PATH")
        if isinstance(sup, str) and sup.strip():
            sup_path = Path(sup.strip())
            if sup_path.is_absolute():
                errors.append(f"[config_hygiene] {rel}: SUPER_CONFIG_PATH must be repo-relative, got {sup!r}.")
            elif not (root / sup_path).is_file():
                errors.append(f"[config_hygiene] {rel}: SUPER_CONFIG_PATH={sup!r} does not exist.")
        merged = _load_merged_config(root, path)
        out_dir = raw.get("OUTPUTS_DIR")
        if isinstance(out_dir, str) and out_dir.strip():
            norm = out_dir.strip()
            if not (norm.startswith("./outputs/") or norm.startswith("outputs/")):
                errors.append(f"[config_hygiene] {rel}: OUTPUTS_DIR={norm!r} must be portable under ./outputs/.")
        epochs = merged.get("EPOCHS")
        split = str(merged.get("INFERENCE_SPLIT", "")).strip().lower()
        if isinstance(epochs, (int, float)) and epochs > 0 and split == "test":
            errors.append(f"[config_hygiene] {rel}: Training config (EPOCHS={epochs}) must not set INFERENCE_SPLIT: test.")
        # Enforce frozen P0 zeros on all StrataMOT configs (excluding official MOTIP E0 baselines).
        if merged.get("RIDE_DORMANT_ENABLED"):
            for k, expected in (
                ("RIDE_DORMANT_AUX_WEIGHT", 0.0),
                ("RIDE_DORMANT_SPATIAL_VEL", 0.0),
                ("RIDE_DORMANT_SPATIAL_PENALTY", 0.0),
                ("RIDE_DORMANT_RESTORE_ANCHOR", False),
                ("RIDE_DORMANT_RESTORE_QUERY_ALPHA", 0.0),
            ):
                if merged.get(k) != expected:
                    errors.append(f"[frozen_p0] {rel}: {k}={merged.get(k)!r}, expected {expected!r}.")
    return errors


def check_compat_guards(root: Path) -> list[str]:
    errors = []
    sae = root / "submit_and_evaluate.py"
    if sae.is_file() and '["python", "TrackEval/' in sae.read_text(encoding="utf-8"):
        errors.append("[compat_guard] submit_and_evaluate.py hardcodes 'python' instead of sys.executable.")
    tr = root / "data" / "transforms.py"
    if tr.is_file():
        txt = tr.read_text(encoding="utf-8")
        if "_get_params" in txt and "make_params" not in txt:
            errors.append("[compat_guard] data/transforms.py uses _get_params without torchvision make_params fallback.")
    return errors


def run_all_checks(root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    errors.extend(check_root_hygiene(root))
    errors.extend(check_tracked_artifacts(root))
    errors.extend(check_model_ast_invariants(root))
    errors.extend(check_config_hygiene(root))
    errors.extend(check_compat_guards(root))
    return errors


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPO_ROOT
    errors = run_all_checks(root)
    if errors:
        print(f"LINT FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print("  -", err, file=sys.stderr)
        return 1
    print("LINT OK: all StrataMOT repository invariants passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
