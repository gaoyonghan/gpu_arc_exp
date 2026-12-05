"""Map YOLOE's prompt-free vocabulary with its published MobileCLIP matcher."""
from contextlib import chdir
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def category_mapping(source_dir):
    root = Path(source_dir).resolve()
    sys.path.insert(0, str(root))
    tags = root / 'tools/ram_tag_list.txt'
    names = tags.read_text().splitlines()
    spec = importlib.util.spec_from_file_location('yoloe_official_mapping', root / 'tools/eval_open_ended.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    with TemporaryDirectory() as tmp, chdir(root):
        vocabulary = Path(tmp) / 'vocabulary.json'
        vocabulary.write_text(json.dumps([{'category_id': i + 1, 'native_id': i} for i in range(len(names))]))
        official.setup_seed(0)
        matcher = official.LVISOpenEndedEval('', str(vocabulary), str(tags))
        return {row['native_id']: row['category_id'] for row in matcher.match(1, 0)}
