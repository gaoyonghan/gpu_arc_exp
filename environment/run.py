"""Run a project entry point with packages from the restored segmentation venv."""

import argparse
import os
import runpy
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=Path("environment/venv"))
    parser.add_argument("entry", help="Project script or Python module")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if sys.version_info[:2] != (3, 10) or not sys.flags.no_site:
        parser.error("Run this command with Python 3.10 and -I -S -B")
    project = Path(__file__).resolve().parents[1]
    venv = (project / args.venv).resolve()
    packages = venv / "lib/python3.10/site-packages"

    sys.path.insert(0, str(project))
    sys.path.append(str(packages))
    sys.prefix = sys.exec_prefix = str(venv)
    os.environ.setdefault("PYDANTIC_DISABLE_PLUGINS", "__all__")
    sys.argv = [args.entry, *args.arguments]
    if args.entry in {"run_inference.py", "evaluate.py"}:
        runpy.run_path(str(project / args.entry), run_name="__main__")
    else:
        runpy.run_module(args.entry, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
