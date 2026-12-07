"""Read JSON configuration objects for the command-line entry points."""

from src.io import read, require


def load_json(path):
    config = read(path)
    require(isinstance(config, dict), f"Expected a JSON object in {path}")
    return config
