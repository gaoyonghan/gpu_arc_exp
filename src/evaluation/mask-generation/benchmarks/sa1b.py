"""Use the first released point for each SA-1B instance."""
import json

from ..metrics import canonical_rle
from .common import point_sample


def samples(data, output, spec, frames):
    for path in sorted(data.rglob("sa_*.json")):
        image = path.with_suffix(".jpg")
        if not image.is_file():
            continue
        for index, ann in enumerate(json.loads(path.read_text()).get("annotations", [])):
            if ann.get("point_coords"):
                yield point_sample(
                    f"{path.stem}:{index}", image, ann["point_coords"][0],
                    canonical_rle(ann["segmentation"]),
                )


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("SA-1B-val")
