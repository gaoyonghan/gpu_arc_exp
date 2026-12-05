import torch

from ..contracts import Postprocessor


class TopKPostprocessor(Postprocessor):
    """Rank the original class scores in the shared ranked prediction schema."""

    def postprocess(self, class_scores, top_k):
        scores, class_ids = class_scores.topk(min(top_k, class_scores.shape[-1]), dim=-1)
        return [
            [
                {"class_id": int(class_id), "score": float(score)}
                for class_id, score in zip(row_ids, row_scores)
            ]
            for row_scores, row_ids in zip(scores.cpu(), class_ids.cpu())
        ]


class UltralyticsProbsTopKPostprocessor(Postprocessor):
    def postprocess(self, results, top_k):

        predictions = []
        for result in results:
            if result.probs is None:
                raise RuntimeError("Ultralytics result does not contain classification probabilities")

            probabilities = torch.as_tensor(result.probs.data).detach().float().cpu()
            count = min(top_k, probabilities.numel())
            scores, class_ids = probabilities.topk(count)
            predictions.append(
                [
                    {"class_id": int(class_id), "score": float(score)}
                    for score, class_id in zip(scores, class_ids)
                ]
            )
        return predictions


class ReversedBinaryTopK(TopKPostprocessor):
    """The author's class 0 is score column 1, and class 1 is column 0."""

    def postprocess(self, class_scores, top_k):
        return super().postprocess(class_scores.flip(-1), top_k)


class PerHeadTopKPostprocessor(TopKPostprocessor):
    def postprocess(self, scores_by_head, top_k):
        rank = super().postprocess
        rankings = {name: rank(scores, top_k) for name, scores in scores_by_head.items()}
        return [dict(zip(rankings, rows)) for rows in zip(*rankings.values(), strict=True)]


class BinaryProbabilityPostprocessor(Postprocessor):
    def postprocess(self, logits, top_k):
        positive = logits.reshape(-1).sigmoid().float()
        probabilities = torch.stack([1 - positive, positive], dim=1)
        first = (positive >= 0.5).long()
        ids = torch.stack([first, 1 - first], dim=1)[:, :top_k]
        scores = probabilities.gather(1, ids)
        return [[{'class_id': label, 'score': score} for label, score in zip(labels, values)]
                for labels, values in zip(ids.tolist(), scores.tolist())]
