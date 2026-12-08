import importlib.util
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def shared_evaluator():
    path=Path(__file__).resolve().parents[4]/"evaluate.py"
    spec=importlib.util.spec_from_file_location("_project_mask_evaluator",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def decode_mask(value):
    import numpy as np
    from pycocotools import mask as masks
    if isinstance(value,list):return [shared_evaluator().canonical_rle(mask) for mask in value]
    if "slices" in value:
        array=np.stack([decode_mask(mask) for mask in value["slices"]])
        if list(array.shape)!=value["shape"]:raise ValueError("Volume shape mismatch")
        return array
    return masks.decode(shared_evaluator().canonical_rle(value)).astype(bool)
