import torch


def binary_probability(scores, top_k):
    positive = scores.squeeze(-1).sigmoid().float()
    probabilities = torch.stack([1 - positive, positive], dim=1)
    # The model assigns equality at the 0.5 threshold to its positive class.
    first = (positive >= 0.5).long()
    ids = torch.stack([first, 1 - first], dim=1)[:, :top_k]
    ranked = probabilities.gather(1, ids)
    return [[{'class_id': label, 'score': score} for label, score in zip(labels, values)]
            for labels, values in zip(ids.tolist(), ranked.tolist())]
