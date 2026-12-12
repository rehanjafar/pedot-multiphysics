"""Bootstrap a dedicated checkout-local environment with the standard library."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-studio"


def main():
    if sys.version_info < (3, 11):
        print("PEDOT Studio needs Python 3.11 or newer with venv and pip.", file=sys.stderr)
        return 1
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = ENV / ".pedot-install"
    # Editable source updates do not need another download. Reinstall after a
    # move or a requirements change. Only a successful install sets the marker.
    stamp = hashlib.sha256(str(ROOT).encode() + (ROOT / "pyproject.toml").read_bytes()).hexdigest()
    if ENV.is_symlink() or (ENV.exists() and not (ENV / "pyvenv.cfg").is_file()):
        print(f"Cannot use {ENV}: expected a dedicated virtual environment.", file=sys.stderr)
        return 1
    if not python.is_file():
        print("Creating a private Python environment for PEDOT Studio…", flush=True)
        subprocess.run([sys.executable, "-I", "-m", "venv", str(ENV)], check=True)
    if not marker.is_file() or marker.read_text().strip() != stamp:
        print("Installing project dependencies. The first launch requires internet.", flush=True)
        subprocess.run(
            [str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check", "-e", "."],
            cwd=ROOT, check=True,
        )
        marker.write_text(stamp)
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        args.insert(0, "studio")
    command = [str(python), "-I", "-m", "pedot_sim.cli", *args]
    if os.name == "posix":
        os.execv(str(python), command)
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Studio setup failed: {exc}", file=sys.stderr)
        print("Check Python 3.11+, venv, pip, write access and network availability.", file=sys.stderr)
        sys.exit(1)
