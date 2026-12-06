import json
from pathlib import Path


def write_gt(rows, output):
    """Write sample IDs and paths relative to the manifest."""
    output = Path(output)
    lines = [
        json.dumps(
            {"sample_id": identifier, "target": {"mask": mask}}, ensure_ascii=False
        )
        + "\n"
        for identifier, mask in rows
    ]
    if not lines:
        raise ValueError("No labelled masks found")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(lines), encoding="utf-8")
    return len(lines)
