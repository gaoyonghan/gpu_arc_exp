import numpy as np
from pycocotools import mask as masks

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
