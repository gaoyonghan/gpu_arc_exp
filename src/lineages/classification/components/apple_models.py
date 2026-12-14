"""Load the Apple models from the source trees shipped with their weights."""

from importlib import import_module
from pathlib import Path
import sys


def import_model_source(model_path, source_dir, package):
    source = (Path(model_path).parent / source_dir).resolve(strict=True)
    sys.path.insert(0, str(source))
    try:
        module = import_module(package)
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise ImportError(f"{package} was imported from outside {source}")
        return module
    finally:
        sys.path.remove(str(source))


def build_fastvit(model_path, source_dir):
    models = import_model_source(model_path, source_dir, "models")
    return models.fastvit_ma36(pretrained=False, inference_mode=True)
