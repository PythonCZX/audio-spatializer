"""Shared pytest configuration."""

import os
import sys
from pathlib import Path


def pytest_configure(config) -> None:
    """Ensure local venv bin (including static ffmpeg/ffprobe) is on PATH."""
    venv_bin = str(Path(sys.prefix) / "bin")
    current_path = os.environ.get("PATH", "")
    if venv_bin not in current_path.split(os.pathsep):
        os.environ["PATH"] = f"{venv_bin}{os.pathsep}{current_path}"
