"""Select reference cases and export one target volume per organ."""
from pathlib import Path

import numpy as np

from .common import encode_mask


def samples(data, output, spec, frames):
    import SimpleITK as sitk

    root = data / "FLARE22Train"
    for case in spec["cases"]:
        name = Path(case).name.removesuffix(".nii.gz")
        truth = sitk.GetArrayFromImage(sitk.ReadImage(str(root / "labels" / case)))
        indices = list(range(len(truth)))
        if frames:
            indices = [i for i in indices if (truth[i] > 0).any()][:frames]
        truth = truth[indices]
        labels = [int(x) for x in np.unique(truth) if x > 0]
        boxes = []
        for z, image in enumerate(truth):
            for label in labels:
                y, x = np.where(image == label)
                if len(x):
                    box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
                    boxes.append({"slice": z, "label": label, "box": box})
        request = {
            "sample_id": name, "kind": "volume-box",
            "volume_file": str(root / "images" / (name + "_0000.nii.gz")),
            "slice_indices": indices, "boxes": boxes, "object_ids": labels,
        }
        targets = [
            {"sample_id": f"{name}:{label}", "target": encode_mask(truth == label)}
            for label in labels
        ]
        yield request, targets


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("FLARE22Train")
