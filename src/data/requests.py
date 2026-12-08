import json
from pathlib import Path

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
            yield row
