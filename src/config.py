import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project_path(path):
    return PROJECT_DIR / Path(path).expanduser()
