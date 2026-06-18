"""Single-command QA gate entrypoint."""

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Run closed-loop QA suite and write qa_report.json."""
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    venv_bin = str(Path(sys.prefix) / "bin")
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_closed_loop.py", "-v"],
        cwd=str(repo_root),
        env=env,
        check=False,
    )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
