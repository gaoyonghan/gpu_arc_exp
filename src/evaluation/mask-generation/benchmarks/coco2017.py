"""Use LVIS v1 validation annotations with COCO train2017/val2017 images."""
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from pycocotools.coco import COCO

from .common import point_sample


def samples(data, output, spec, frames):
    coco = COCO(str(data / "annotations/lvis_v1_val.json"))
    for image_id in sorted(coco.getImgIds()):
        info = coco.imgs[image_id]
        if info.get("coco_url"):
            url = Path(urlparse(info["coco_url"]).path)
            image = data / url.parent.name / url.name
        else:
            image = data / "val2017" / info.get("file_name", f"{image_id:012d}.jpg")
        if not image.is_file():
            raise FileNotFoundError(image)
        for ann in coco.imgToAnns[image_id]:
            if ann.get("iscrowd", False):
                continue
            mask = coco.annToMask(ann).astype(np.uint8)
            if not mask.any():
                continue
            distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            y, x = np.unravel_index(distance.argmax(), mask.shape)
            yield point_sample(str(ann["id"]), image, [int(x), int(y)], coco.annToRLE(ann))


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("COCO-2017")
