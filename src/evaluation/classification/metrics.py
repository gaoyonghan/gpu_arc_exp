from collections import Counter
from importlib import import_module


def multilabel_auroc(targets, predictions, num_classes):
    """Average ROC AUC over classes with both positive and negative samples."""
    roc_auc_score = import_module("sklearn.metrics").roc_auc_score

    if not targets or targets.keys() != predictions.keys() or num_classes < 1:
        raise ValueError('AUROC requires matched samples and a positive class count')
    classes = range(num_classes)
    scores = []
    for key, labels in targets.items():
        rows = predictions[key]
        by_id = {row['class_id']: row['score'] for row in rows}
        if len(rows) != num_classes or by_id.keys() != set(classes):
            raise ValueError(f'Expected a score for every class: {key}')
        if not isinstance(labels, list) or not set(labels).issubset(classes):
            raise ValueError(f'Invalid positive class IDs: {key}')
        scores.append(by_id)
    per_class = []
    for idx in classes:
        truth = [idx in labels for labels in targets.values()]
        values = [row[idx] for row in scores]
        per_class.append(float(roc_auc_score(truth, values)) if len(set(truth)) > 1 else None)
    valid = [auc for auc in per_class if auc is not None]
    return {'macro_auroc': sum(valid) / len(valid) if valid else None,
            'per_class_auroc': per_class, 'scored_classes': len(valid)}


def multilabel_f1(targets, predictions, *, supported_only=False, exclude_class_ids=()):
    """Score native class IDs; macro F1 averages tags with positive GT support."""
    if not targets or targets.keys() != predictions.keys():
        raise ValueError('Multilabel GT and prediction sample IDs must match')
    truth, predicted, hits = Counter(), Counter(), Counter()
    excluded = set(exclude_class_ids)
    for key, labels in targets.items():
        if not isinstance(labels, list):
            raise ValueError('Multilabel GT must contain lists of class IDs')
        actual = set(labels)
        selected = {row['class_id'] for row in predictions[key]}
        if actual & excluded:
            raise ValueError('GT contains an excluded class')
        selected -= excluded
        truth.update(actual)
        predicted.update(selected)
        hits.update(actual & selected)
    if not truth:
        raise ValueError('No positive GT labels to score')
    count = sum(predicted[i] for i in truth) if supported_only else sum(predicted.values())
    micro = 2 * sum(hits.values()) / (sum(truth.values()) + count)
    macro = sum(2 * hits[i] / (truth[i] + predicted[i]) for i in truth) / len(truth)
    return {'micro_f1': micro, 'macro_f1': macro}


def top_k_accuracy(targets, predictions, k):
    scored = 0
    correct = 0
    for sample_id, target in targets.items():
        ranked = predictions.get(sample_id)
        if ranked is None:
            continue
        class_ids = [item["class_id"] for item in ranked[:k]]
        scored += 1
        correct += target in class_ids
    if scored == 0:
        raise ValueError("No predictions matched benchmark ground truth")
    return correct / scored, scored
