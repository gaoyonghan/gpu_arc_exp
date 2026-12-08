#!/usr/bin/env python3
"""Install and activate the bundled mask-generation environment."""

from pathlib import Path
import os
import subprocess
import sys
import tarfile


ENVIRONMENT_DIR = Path(__file__).resolve().parent
ARCHIVE = ENVIRONMENT_DIR / "mask-generation-venvs.tar.gz"
INSTALL_DIR = Path("/opt/mask-generation-env")


def install_environment():
    activation_script = INSTALL_DIR / "bin" / "activate"
    if activation_script.exists():
        return activation_script

    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Environment archive not found: {ARCHIVE}")

    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        archive.extractall(Path("/opt"))

    unpack_script = INSTALL_DIR / "bin" / "conda-unpack"
    if unpack_script.exists():
        subprocess.run([str(unpack_script)], check=True)

    if not activation_script.exists():
        raise FileNotFoundError(f"Environment activation script not found: {activation_script}")
    return activation_script


def main():
    activation_script = install_environment()
    print(f"source {activation_script}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print(f"Environment setup failed: {error}", file=sys.stderr)
        sys.exit(1)
