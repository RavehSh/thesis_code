"""Repo-level locations, so scripts do not depend on their own depth in the folder tree."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "out"
DATA_ROOT = REPO_ROOT / "data"
