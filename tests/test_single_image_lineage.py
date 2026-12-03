import unittest

from src.lineages.classification.single_image_classifier.pipeline import SingleImageClassifierLineage


class RecordingLoader:
    def __init__(self, calls):
        self.calls = calls

    def load(self, model_record, runtime):
        self.calls.append("load")
        return {"model_id": model_record["model_id"]}


class RecordingProcessor:
    def __init__(self, calls):
        self.calls = calls

    def process(self, images, model_bundle):
        self.calls.append("process")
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


class RecordingDecoder:
    def __init__(self, calls):
        self.calls = calls

    def decode(self, model_output, top_k):
        self.calls.append(("decode", top_k))
        return [{"count": model_output["count"], "top_k": top_k}]


class SingleImageLineageTests(unittest.TestCase):
    def test_lineage_owns_order_and_components_own_steps(self):
        calls = []
        components = {
            "loader": RecordingLoader(calls),
            "processor": RecordingProcessor(calls),
            "predictor": RecordingPredictor(calls),
            "decoder": RecordingDecoder(calls),
        }
        model_bundle = components["loader"].load({"model_id": "demo"}, object())
        lineage = SingleImageClassifierLineage(model_bundle, components, object())

        result = lineage.predict_batch(["a", "b"], top_k=3)

        self.assertEqual(result, [{"count": 2, "top_k": 3}])
        self.assertEqual(calls, ["load", "process", "move", "predict", ("decode", 3)])


if __name__ == "__main__":
    unittest.main()
