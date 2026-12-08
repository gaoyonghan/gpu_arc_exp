"""Restore the segmentation environments and emit Bash activation commands."""

import argparse
import os
import shlex
import subprocess
import sys
from fcntl import LOCK_EX, flock
from pathlib import Path
from shutil import rmtree
from venv import EnvBuilder

ENVIRONMENTS = ("venv", "venv_tf")
INSTALL_DIR = Path("/opt/segmentation-env")
SITE_PACKAGES = Path("lib/python3.10/site-packages")
ARCHIVE = Path(__file__).resolve().with_name("segmentation-venvs.tar.gz")


def environment_ready(directory: Path) -> bool:
    return (
        (directory / "pyvenv.cfg").is_file()
        and (directory / "bin/activate").is_file()
        and os.access(directory / "bin/python", os.X_OK)
        and any((directory / SITE_PACKAGES).glob("*"))
    )


def restore_environments(install_dir: Path) -> None:
    install_dir.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(install_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(descriptor, LOCK_EX)
        _restore_environments(install_dir)
    finally:
        os.close(descriptor)


def _restore_environments(install_dir: Path) -> None:
    staging = install_dir / ".restoring"
    if staging.exists():
        rmtree(staging)

    missing = []
    for name in ENVIRONMENTS:
        directory = install_dir / name
        if environment_ready(directory):
            continue
        if directory.exists() or directory.is_symlink():
            raise RuntimeError(f"环境不完整，请检查或移开 {directory} 后重试")
        missing.append(name)

    if not missing:
        return

    print(
        f"正在将 {', '.join(missing)} 解压到 {install_dir}", file=sys.stderr, flush=True
    )
    staging.mkdir()
    try:
        builder = EnvBuilder(symlinks=True, with_pip=False)
        for name in missing:
            builder.create(staging / name)

        members = [str(Path(name) / SITE_PACKAGES) for name in missing]
        subprocess.run(
            [
                "tar",
                "-xzf",
                str(ARCHIVE),
                "--no-same-owner",
                "-C",
                str(staging),
                "--",
                *members,
            ],
            check=True,
            stdout=sys.stderr,
        )

        for name in missing:
            restored = staging / name
            destination = install_dir / name
            activate = restored / "bin/activate"
            script = activate.read_text(encoding="utf-8")
            # Bash's activation script contains the absolute path used by venv.
            script = script.replace(
                f"VIRTUAL_ENV={shlex.quote(str(restored))}\n",
                f"VIRTUAL_ENV={shlex.quote(str(destination))}\n",
            )
            activate.write_text(script, encoding="utf-8")
            restored.rename(destination)
    finally:
        rmtree(staging)


def activation_commands(install_dir: Path, name: str) -> str:
    libraries = {
        environment: sorted(
            str(path)
            for path in (install_dir / environment / SITE_PACKAGES).glob("nvidia/*/lib")
            if path.is_dir()
        )
        for environment in ENVIRONMENTS
    }
    managed = set(libraries["venv"]) | set(libraries["venv_tf"])
    inherited = [
        path
        for path in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if path and path not in managed
    ]
    library_path = os.pathsep.join(libraries[name] + inherited)
    activate = shlex.quote(str(install_dir / name / "bin/activate"))
    return f"source {activate} && export LD_LIBRARY_PATH={shlex.quote(library_path)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="恢复分割环境并输出供当前 Bash 执行的激活命令"
    )
    parser.add_argument("environment", nargs="?", choices=ENVIRONMENTS, default="venv")
    parser.add_argument(
        "--install-dir",
        type=Path,
        default=INSTALL_DIR,
        help="环境目录，默认 /opt/segmentation-env",
    )
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 10):
        parser.error("请使用 Python 3.10 运行此脚本")
    install_dir = args.install_dir.expanduser().resolve()
    restore_environments(install_dir)
    print(activation_commands(install_dir, args.environment))


if __name__ == "__main__":
    main()
