"""按样本 ID 配对预测和 GT。DIODE 读取传感器掩码，NYUv2 将毫米转换为米并应用裁剪，两者共用逐图评分和汇总。"""

import json

import numpy as np
from PIL import Image

from src.config import ROOT
from src.evaluation.depth_estimation.metrics import score


def index(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records = {row["sample_id"]: row for row in rows}
    if len(records) != len(rows) or not records:
        raise ValueError(f"Duplicate sample IDs or empty manifest: {path}")
    return records


def diode_target(root, row):
    return (
        np.load(root / row["depth_path"]),
        np.load(root / row["mask_path"]),
        0.6,
        350.0,
    )


def nyuv2_target(root, row):
    with Image.open(root / row["depth_path"]) as image:
        depth = np.asarray(image, dtype=np.float64) / 1000
    mask = np.zeros(depth.shape, dtype=bool)
    mask[45:471, 41:601] = True
    return depth, mask, 0.001, 10.0


TARGETS = {"diode_val": diode_target, "nyuv2_test": nyuv2_target}


def evaluate(config):
    load_target = TARGETS[config["benchmark"]]
    predictions = ROOT / config["predictions"]
    labels = ROOT / config["ground_truth"]
    actual, expected = index(predictions), index(labels)
    if actual.keys() != expected.keys():
        raise ValueError("Prediction and ground-truth sample IDs differ")
    results = []
    for sample_id, row in actual.items():
        gt = expected[sample_id]
        target, mask, minimum, maximum = load_target(labels.parent, gt)
        depth = np.load(predictions.parent / row["prediction_path"])
        results.append(
            score(depth, target, mask, row["prediction_type"], minimum, maximum)
        )
    return {
        "benchmark": config["benchmark"],
        "samples": len(results),
        "metrics": {
            name: float(np.mean([r[name] for r in results]))
            for name in config["metrics"]
        },
    }
