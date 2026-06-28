from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def _candidate_commands() -> list[list[str]]:
    env_python = os.environ.get("MAVERIK_PYTHON") or os.environ.get("PYTHON_BIN")
    commands: list[list[str]] = []
    if env_python:
        commands.append([env_python])
    if os.name == "nt":
        commands.extend(
            [
                ["py", "-3"],
                ["python"],
                ["python3"],
            ]
        )
    else:
        commands.extend(
            [
                ["python3.13"],
                ["/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13"],
                ["/usr/local/bin/python3"],
                ["/opt/homebrew/bin/python3.13"],
                ["/usr/bin/python3"],
                ["python3"],
                ["python"],
            ]
        )
    return commands


def _exists(command: list[str]) -> bool:
    executable = command[0]
    if os.path.isabs(executable):
        return Path(executable).exists()
    return shutil.which(executable) is not None


def _has_tkinter(command: list[str]) -> bool:
    if not _exists(command):
        return False
    return subprocess.run(
        command + ["-c", "import tkinter"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def _python_label(command: list[str]) -> str:
    probe = subprocess.run(
        command
        + [
            "-c",
            "import sys; print(sys.executable + ' ' + sys.version.split()[0])",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return probe.stdout.strip() or " ".join(command)


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def _run(command: list[str]) -> None:
    print("+ " + " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    selected: list[str] | None = None
    for command in _candidate_commands():
        if _has_tkinter(command):
            selected = command
            break

    if selected is None:
        print("Python with Tkinter was not found.")
        print("Install Python 3.11+ from python.org and enable Add Python to PATH.")
        return 1

    print("Using Python: " + _python_label(selected), flush=True)
    if VENV.exists():
        shutil.rmtree(VENV)
    _run(selected + ["-m", "venv", str(VENV)])

    python = _venv_python()
    _run([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    _run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])

    if not _has_tkinter([str(python)]):
        print("The virtual environment Python has no Tkinter.")
        return 1

    print("MAVERIK installed.")
    print("Run: python run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
