"""Export PBench level 0 text prompts and instance sets."""
import json

from ..metrics import canonical_rle
from .common import encode_mask, parquet_images


def samples(data, output, spec, frames):
    for request, row, _ in parquet_images(data, output, "level_0-*.parquet"):
        request.update(kind="image-text", text=row["expression"])
        masks = row["masks"]
        if isinstance(masks, str):
            masks = json.loads(masks)
        target = [encode_mask(canonical_rle(mask)) for mask in masks]
        yield request, {"sample_id": request["sample_id"], "target": target}


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("PBench")
