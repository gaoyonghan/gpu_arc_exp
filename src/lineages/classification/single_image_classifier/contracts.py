"""Small contracts for the components used by a classification lineage."""


class ModelLoader:
    def load(self, model_path, options, runtime):
        raise NotImplementedError


class InputProcessor:
    def process(self, images, model_bundle):
        raise NotImplementedError

    def move_inputs(self, inputs, runtime):
        return runtime.move_batch(inputs)


class Predictor:
    def predict(self, model_bundle, inputs, runtime):
        raise NotImplementedError


class Decoder:
    def decode(self, model_output, top_k):
        raise NotImplementedError
