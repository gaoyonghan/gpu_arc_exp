import json
from pathlib import Path
from .metrics import shared_evaluator, decode_mask

def read_rows(path):
    rows={}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():continue
            row=json.loads(line);key=str(row["sample_id"])
            if key in rows:raise ValueError(f"Duplicate sample ID: {key}")
            rows[key]=row
    return rows

def evaluate(config):
    targets=read_rows(config["ground_truth"])
    predictions=read_rows(config["predictions"])
    if not targets or set(targets)!=set(predictions):
        raise ValueError(f"Prediction/GT membership mismatch, missing={len(set(targets)-set(predictions))}, extra={len(set(predictions)-set(targets))}")
    def pairs():
        for key,target in targets.items():
            truth=decode_mask(target["target"])
            prediction=decode_mask(predictions[key]["prediction"])
            if "valid" in target:
                valid=decode_mask(target["valid"])
                truth=truth & valid;prediction=prediction & valid
            yield {"sample_id":key,"truth":truth,"prediction":prediction,"group":target.get("group",key)}
    result=shared_evaluator().evaluate(pairs())
    return {"benchmark":config["benchmark"],**result,"ground_truth_samples":len(targets),"prediction_samples":len(predictions)}
