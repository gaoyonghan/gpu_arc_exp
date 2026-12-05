import unittest

from src.lineages.classification.direct_score_classification.pipeline import DirectScoreClassificationLineage


class RecordingLoader:
    def __init__(self, calls):
        self.calls = calls

    def load(self, model_path, options, runtime):
        self.calls.append("load")
        return {"source": model_path}


class RecordingPreprocessor:
    def __init__(self, calls):
        self.calls = calls

    def preprocess(self, images, model_bundle):
        self.calls.append("preprocess")
        return images

    def move_inputs(self, inputs, runtime):
        self.calls.append("move")
        return inputs


class RecordingPredictor:
    def __init__(self, calls):
        self.calls = calls

    def predict(self, model_bundle, inputs, runtime):
        self.calls.append("predict")
        return {"count": len(inputs)}


class RecordingPostprocessor:
    def __init__(self, calls):
        self.calls = calls

    def postprocess(self, model_output, top_k):
        self.calls.append(("postprocess", top_k))
        return [{"count": model_output["count"], "top_k": top_k}]


class DirectScoreLineageTests(unittest.TestCase):
    def test_postprocessor_preserves_raw_scores_and_class_order(self):
        import torch

        from src.lineages.classification.direct_score_classification.components.postprocessors import TopKPostprocessor

        ranked = TopKPostprocessor().postprocess(torch.tensor([[-3.0, 4.0, 2.0]]), 2)
        self.assertEqual(ranked, [[{"class_id": 1, "score": 4.0}, {"class_id": 2, "score": 2.0}]])

    def test_lineage_owns_order_and_components_own_steps(self):
        calls = []
        components = {
            "loader": RecordingLoader(calls),
            "preprocessor": RecordingPreprocessor(calls),
            "predictor": RecordingPredictor(calls),
            "postprocessor": RecordingPostprocessor(calls),
        }
        model_bundle = components["loader"].load("/models/demo", {}, object())
        lineage = DirectScoreClassificationLineage(model_bundle, components, object())

        result = lineage.predict_batch(["a", "b"], top_k=3)

        self.assertEqual(result, [{"count": 2, "top_k": 3}])
        self.assertEqual(calls, ["load", "preprocess", "move", "predict", ("postprocess", 3)])


if __name__ == "__main__":
    unittest.main()
