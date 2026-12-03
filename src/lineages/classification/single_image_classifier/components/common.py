from src.lineages.classification.single_image_classifier.contracts import Decoder, InputProcessor


class IdentityProcessor(InputProcessor):
    """Keep host-side image objects unchanged for libraries that own preprocessing."""

    def process(self, images, model_bundle):
        return images

    def move_inputs(self, inputs, runtime):
        return inputs


class SoftmaxTopKDecoder(Decoder):
    """Convert classification logits into the shared ranked prediction schema."""

    def decode(self, logits, top_k):
        scores, class_ids = logits.softmax(dim=-1).topk(min(top_k, logits.shape[-1]), dim=-1)
        return [
            [
                {"class_id": int(class_id), "score": float(score)}
                for class_id, score in zip(row_ids, row_scores)
            ]
            for row_scores, row_ids in zip(scores.cpu(), class_ids.cpu())
        ]
