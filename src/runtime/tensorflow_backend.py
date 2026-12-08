from contextlib import nullcontext


class TensorFlowBackend:
    def __init__(self, config):
        self.device = config["device"]

    def inference_context(self):
        import tensorflow as tf

        if self.device == "cpu":
            return tf.device("/CPU:0")
        if self.device.startswith("cuda"):
            return tf.device(f"/GPU:{self.device.partition(':')[2] or 0}")
        return nullcontext()
