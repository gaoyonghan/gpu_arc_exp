import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
PATH_FIELDS = ("image", "frames_dir", "initial_masks_dir", "volume_file")


def read_requests(path):
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["sample_id"])
            if key in seen:
                raise ValueError(f"Duplicate input sample ID: {key}")
            seen.add(key)
            if "truth" in row or "target" in row:
                raise ValueError("Inference manifests contain user inputs and prompts")
            for field in PATH_FIELDS:
                if field in row:
                    value = Path(row[field])
                    if value.is_absolute():
                        raise ValueError(f"{field} must be relative to the project root: {key}")
                    row[field] = str(PROJECT / value)
            yield row
