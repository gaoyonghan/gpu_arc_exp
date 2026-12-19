import numpy as np
from pycocotools import mask as masks
from PIL import Image

def encode_mask(value):
    if isinstance(value,dict):
        value=dict(value)
        if isinstance(value.get("counts"),bytes):value["counts"]=value["counts"].decode("ascii")
        return value
    value=np.asarray(value,dtype=bool)
    if value.ndim==3: return {"slices":[encode_mask(plane) for plane in value],"shape":list(value.shape)}
    result=masks.encode(np.asfortranarray(value,dtype=np.uint8))
    result["counts"]=result["counts"].decode("ascii")
    return result

class MaskPostprocessor:
    def postprocess(self,rows):
        result=[]
        for row in rows:
            prediction=row["prediction"]
            value=[encode_mask(mask) for mask in prediction] if isinstance(prediction,list) else encode_mask(prediction)
            result.append({**row,"prediction":value})
        return result


# Copyright (c) 2025 Technology Innovation Institute (TII), UAE.
# Resize/NMS extracted from Falcon-Perception/eval/metrics.py; no scoring.


def _to_bytes_rle(rle: dict) -> dict:
    """Return a copy of *rle* with counts as bytes (pycocotools requirement)."""
    out = rle.copy()
    if isinstance(out.get("counts"), str):
        out["counts"] = out["counts"].encode("utf-8")
    return out


def resize_rle(rle: dict, target_h: int, target_w: int) -> dict:
    """Resize a COCO RLE mask to ``(target_h, target_w)`` via nearest-neighbor.

    Returns *rle* unchanged if the dimensions already match.
    """
    (cur_h, cur_w) = rle["size"]
    if cur_h == target_h and cur_w == target_w:
        return rle
    binary = masks.decode(_to_bytes_rle(rle))
    resized = np.asfortranarray(
        np.array(
            Image.fromarray(binary).resize((target_w, target_h), Image.NEAREST)
        ).astype(np.uint8)
    )
    new_rle = masks.encode(resized)
    if isinstance(new_rle.get("counts"), bytes):
        new_rle["counts"] = new_rle["counts"].decode("utf-8")
    return new_rle


def nms(rles: list[dict], iou_threshold: float) -> list[dict]:
    """Greedy NMS on COCO-RLE masks, suppressing smaller overlapping masks.

    Masks are sorted by area (largest first).  Any mask whose IoU with an
    already-kept mask exceeds ``iou_threshold`` is removed.
    """
    if len(rles) <= 1:
        return rles
    prepped = [_to_bytes_rle(r) for r in rles]
    areas = [int(masks.area(r)) for r in prepped]
    order = list(np.argsort(areas)[::-1])
    iou_mat = np.asarray(masks.iou(prepped, prepped, [False] * len(prepped)))
    keep: list[int] = []
    suppressed: set[int] = set()
    for idx in order:
        if idx in suppressed:
            continue
        keep.append(idx)
        for other in order:
            if other != idx and other not in suppressed:
                if iou_mat[idx, other] > iou_threshold:
                    suppressed.add(other)
    return [rles[i] for i in keep]


POSTPROCESSORS = {"mask_postprocessor": MaskPostprocessor}
