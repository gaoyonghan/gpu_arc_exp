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
