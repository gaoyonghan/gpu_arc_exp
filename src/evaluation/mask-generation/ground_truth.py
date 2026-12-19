"""Mask decoding and benchmark annotation alignment."""
from functools import lru_cache
from pathlib import Path

from .metrics import canonical_rle


def decode_mask(value):
    import numpy as np
    from pycocotools import mask as masks
    if isinstance(value,list):return [canonical_rle(mask) for mask in value]
    if "slices" in value:
        array=np.stack([decode_mask(mask) for mask in value["slices"]])
        if list(array.shape)!=value["shape"]:raise ValueError("Volume shape mismatch")
        return array
    return masks.decode(canonical_rle(value)).astype(bool)


def rle_on_image_grid(rle, height, width):
    """Align a mask to the documented image grid using nearest-neighbor only.

Gold contains 84 released annotations at another proportional resolution.
Never compare RLEs with unequal grids (COCO otherwise returns negative IoUs).
"""
    from pycocotools import mask as masks
    import numpy as np
    from PIL import Image
    rle = canonical_rle(rle)
    if list(rle["size"]) == [height, width]:
        return rle
    old_h, old_w = rle["size"]
    if abs(old_w / old_h - width / height) > 0.02:
        raise ValueError("Annotation aspect ratio does not match the image")
    image = Image.fromarray(masks.decode(rle).astype(np.uint8))
    array = np.asarray(image.resize((width, height), Image.Resampling.NEAREST))
    return masks.encode(np.asfortranarray(array, dtype=np.uint8))


GOLD_SUBSETS = {
    "metaclip_nps": "metaclip", "sa1b_nps": "sa1b", "attributes": "attributes",
    "crowded": "crowded", "fg_food": "fg_food", "fg_sports": "fg_sports_equipment", "wiki_common": "wiki_common",
}


def gold_image_path(data, filename):
    # Dataset contains original metaclip/sa1b images. Names in Gold annotations
    # can repeat across queries but must resolve to exactly one physical image.
    return _gold_image_index(str(data))[Path(filename).name]


@lru_cache(maxsize=2)
def _gold_image_index(data):
    index = {}
    for file in Path(data).rglob('*'):
        if file.is_file() and file.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}:
            if file.name in index: raise ValueError('Ambiguous original Gold image filename')
            index[file.name] = file
    return index
