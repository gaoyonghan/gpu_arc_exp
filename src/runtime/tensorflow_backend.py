from contextlib import nullcontext

try:
    import tensorflow as tf
except ImportError:
    tf = None


class TensorFlowBackend:
    def __init__(self, config):
        self.device = config["device"]

    def inference_context(self):
        if tf is None:
            raise ImportError("The TensorFlow backend requires tensorflow")

        if self.device == "cpu":
            return tf.device("/CPU:0")
        if self.device.startswith("cuda"):
            return tf.device(f"/GPU:{self.device.partition(':')[2] or 0}")
        return nullcontext()
