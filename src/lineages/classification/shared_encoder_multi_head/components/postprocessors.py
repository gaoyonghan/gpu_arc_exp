class PerHeadTopKPostprocessor:
    def postprocess(self, scores_by_head, top_k):
        batch_size = next(iter(scores_by_head.values())).shape[0]
        predictions = [{} for _ in range(batch_size)]
        for name, scores in scores_by_head.items():
            values, indices = scores.topk(min(top_k, scores.shape[-1]), dim=-1)
            for sample, ids, ranked in zip(predictions, indices.tolist(), values.tolist(), strict=True):
                sample[name] = [{"class_id": i, "score": v} for i, v in zip(ids, ranked)]
        return predictions
