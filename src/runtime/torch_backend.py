import torch


class TorchBackend:
    """Use the device exposed by the Torch build installed on the target platform."""

    def __init__(self, config):
        self.device = torch.device(config.get("device", "cpu"))

    def prepare_model(self, model):
        return model.to(self.device)

    def move_batch(self, batch):
        return {name: tensor.to(self.device) for name, tensor in batch.items()}

    def inference_context(self):
        return torch.inference_mode()
