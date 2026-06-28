from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def _has_tkinter(python: Path) -> bool:
    if not python.exists():
        return False
    return subprocess.run(
        [str(python), "-c", "import tkinter"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def main() -> int:
    python = _venv_python()
    if not _has_tkinter(python):
        result = subprocess.run([sys.executable, str(ROOT / "install.py")], cwd=ROOT)
        if result.returncode != 0:
            return result.returncode
        python = _venv_python()

    command = [str(python), str(ROOT / "app.py")] + sys.argv[1:]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
