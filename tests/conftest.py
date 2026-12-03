"""Shared test fixtures. Tests run on a small synthetic star-field dataset (prepare_data --demo),
so they need no downloads and finish in seconds.

    python -m pytest            # from the repo root
Tests for unfinished pieces are SKIPPED with the owner's name; they pass once the TODO is done.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def make_demo_data(out_dir: Path, count: int = 12, patch: int = 64) -> Path:
    subprocess.run(
        [sys.executable, "-m", "src.data.prepare_data", "--demo", "--output-dir", str(out_dir),
         "--max-images", str(count), "--patch-size", str(patch), "--seed", "559"],
        cwd=ROOT, check=True, capture_output=True,
    )
    return out_dir


@pytest.fixture(scope="session")
def demo_data(tmp_path_factory) -> Path:
    return make_demo_data(tmp_path_factory.mktemp("data") / "processed")


def call_or_skip(fn, *args, **kwargs):
    """Call fn; if it is still a TODO stub, skip the test instead of failing it."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as error:
        pytest.skip(f"not implemented yet ({error})")
