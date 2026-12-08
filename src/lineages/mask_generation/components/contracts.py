class ModelLoader:
    def load(self, record, model_path, runtime, runtime_config, output_dir):
        raise NotImplementedError


class Preprocessor:
    def preprocess(self, requests, bundle):
        return requests


class Predictor:
    def predict(self, bundle, requests):
        raise NotImplementedError


class Postprocessor:
    def postprocess(self, rows):
        raise NotImplementedError
