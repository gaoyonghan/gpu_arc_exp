from src.lineages.classification.single_image_classifier.contracts import Postprocessor, Preprocessor


class IdentityPreprocessor(Preprocessor):
    """Keep host-side image objects unchanged for libraries that own preprocessing."""

    def preprocess(self, images, model_bundle):
        return images

    def move_inputs(self, inputs, runtime):
        return inputs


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
