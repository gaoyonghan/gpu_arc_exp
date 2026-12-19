"""Derive half-open box prompts from Finegrain product masks."""
import io

import numpy as np
from PIL import Image

from .common import encode_mask, parquet_images


def samples(data, output, spec, frames):
    for request, row, (width, height) in parquet_images(data, output, "test-*.parquet"):
        with Image.open(io.BytesIO(row["mask"]["bytes"])) as image:
            truth = np.asarray(image.convert("L")) >= 128
        y, x = np.where(truth)
        box = [0, 0, width, height]
        if len(x):
            box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
        request.update(kind="image-box", box=box)
        yield request, {"sample_id": request["sample_id"], "target": encode_mask(truth)}


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("finegrain-product-masks-lite")
