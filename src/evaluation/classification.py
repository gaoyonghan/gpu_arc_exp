import json
from pathlib import Path

from src.evaluation.classification_metrics import top_k_accuracy


def _read_jsonl(path):
    """Yield JSON objects from a newline-delimited JSON file."""
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def evaluate(config):
    """Score prediction JSONL against canonical classification GT JSONL."""
    targets = {
        record["sample_id"]: record["target"]
        for record in _read_jsonl(config["ground_truth"])
    }
    predictions = {
        record["sample_id"]: record["predictions"]
        for record in _read_jsonl(config["predictions"])
    }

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
