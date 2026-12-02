import json
from pathlib import Path

from src.evaluation.classification_metrics import top_k_accuracy
from src.evaluation.registry import create_benchmark


def evaluate(config):
    benchmark = create_benchmark(config["benchmark"], config["annotations"])
    targets = benchmark.load_targets()
    predictions = {}
    with Path(config["predictions"]).open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            predictions[record["sample_id"]] = record["predictions"]

    result = {"benchmark": config["benchmark"]}
    for metric in config.get("metrics", ["top1_accuracy", "top5_accuracy"]):
        if metric == "top1_accuracy":
            value, scored = top_k_accuracy(targets, predictions, 1)
        elif metric == "top5_accuracy":
            value, scored = top_k_accuracy(targets, predictions, 5)
        else:
            raise ValueError(f"Unsupported classification metric: {metric}")
        result[metric] = value
        result["scored_samples"] = scored
    return result
