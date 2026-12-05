import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_gt(rows, output):
    """Publish one complete JSONL; duplicate image IDs would lose labels in evaluate.py."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for sample_id, target in rows:
                if not sample_id or sample_id in seen:
                    raise ValueError(f"Empty or duplicate image ID: {sample_id!r}")
                seen.add(sample_id)
                labels = target.values() if isinstance(target, dict) else [target]
                if not labels or any(type(label) is not int or label < 0 for label in labels):
                    raise ValueError(f"Invalid target for {sample_id}: {target!r}")
                stream.write(json.dumps({"sample_id": sample_id, "target": target}, ensure_ascii=False) + "\n")
            if not seen:
                raise ValueError("No labelled samples in this split")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return len(seen)
