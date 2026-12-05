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
