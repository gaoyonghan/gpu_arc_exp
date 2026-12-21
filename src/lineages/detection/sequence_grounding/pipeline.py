from ..components.postprocessors import generated_text
from ..components.predictors import generate
from ..pipeline import DetectionStages


class SequenceGrounding(DetectionStages):
    predictors = {'generate': generate}
    outputs = {'generated_text': generated_text}

    def predict_batch(self, samples, input_config):
        batch = self.preprocess(samples, self.bundle, input_config)
        # Prompts have independent lengths and local proposal indices.
        sequences = [self.predict(self.bundle.model, inputs) for inputs in batch.inputs]
        return self.postprocess(sequences, batch, input_config, self.bundle)
