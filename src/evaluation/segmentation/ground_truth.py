from pathlib import Path

from src.lineages.segmentation.components.masks import write_mask_manifest


def write_gt(rows, output):
    """Save normalized labels and an index pairing them with prediction IDs."""
    output = Path(output)
    return write_mask_manifest(rows, output, "target", f"{output.stem}_masks")
