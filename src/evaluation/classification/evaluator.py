import json
from pathlib import Path

from src.evaluation.classification.metrics import multilabel_auroc, multilabel_f1, top_k_accuracy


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

    metrics = config.get("metrics", ["top1_accuracy", "top5_accuracy"])
    result = {"benchmark": config["benchmark"]}
    if isinstance(next(iter(targets.values()), None), list):
        if metrics == ['macro_auroc']:
            values = multilabel_auroc(targets, predictions, config['num_classes'])
            return {**result, 'scored_samples': len(targets), **values}
        values = multilabel_f1(targets, predictions, supported_only=config.get('supported_only', False),
                               exclude_class_ids=config.get('exclude_class_ids', ()))
        if not metrics or set(metrics) - values.keys():
            raise ValueError('Multilabel targets require micro_f1 or macro_f1')
        return {**result, 'scored_samples': len(targets), **{k: values[k] for k in metrics}}
    if isinstance(next(iter(targets.values()), None), dict):
        # Canonical multi-head GT stores model class IDs by attribute for each image.
        attributes = dict.fromkeys(name for labels in targets.values() for name in labels)
        result["attributes"] = {}
        for name in attributes:
            labels = {key: row[name] for key, row in targets.items() if name in row}
            ranked = {key: predictions[key][name] for key in labels if key in predictions}
            result["attributes"][name] = _score(labels, ranked, metrics)
    else:
        result.update(_score(targets, predictions, metrics))
    return result


def _score(targets, predictions, metrics):
    result = {}
    for metric in metrics:
        if metric == "top1_accuracy":
            value, scored = top_k_accuracy(targets, predictions, 1)
        elif metric == "top5_accuracy":
            value, scored = top_k_accuracy(targets, predictions, 5)
        else:
            raise ValueError(f"Unsupported classification metric: {metric}")
        result[metric] = value
        result["scored_samples"] = scored
    return result
