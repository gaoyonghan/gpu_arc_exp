from importlib import import_module

import torch


class TorchBackend:
    """Runtime services delegated to the Torch build installed in the environment."""

    def __init__(self, device_config):
        # Keep the existing single-device form while allowing an explicit device list.
        if "devices" in device_config and "device" in device_config:
            raise ValueError("Set either runtime.device or runtime.devices, not both")
        names = (
            device_config["devices"]
            if "devices" in device_config
            else [device_config.get("device", "cpu")]
        )
        if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
            raise ValueError("runtime.devices must be a non-empty list of device names")
        if len(set(names)) != len(names):
            raise ValueError("runtime.devices must not contain duplicates")

        if any(name.partition(":")[0] == "musa" for name in names):
            try:
                import_module("torch_musa")
            except ImportError as error:
                raise RuntimeError("Configured MUSA device requires torch_musa") from error

        self.devices = [torch.device(name) for name in names]
        self.device = self.devices[0]
        if len(self.devices) > 1 and any(device.type != "cuda" for device in self.devices):
            raise ValueError("Multiple devices are currently supported only for CUDA devices")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"Configured device(s) {names}, but Torch CUDA is unavailable")
            device_count = torch.cuda.device_count()
            indices = [
                device.index if device.index is not None else torch.cuda.current_device()
                for device in self.devices
            ]
            if len(set(indices)) != len(indices):
                raise ValueError("runtime.devices resolves to duplicate CUDA devices")
            if any(index < 0 or index >= device_count for index in indices):
                raise RuntimeError(
                    f"Configured CUDA devices {names}, but Torch reports {device_count} device(s)"
                )
            self.device_ids = indices
        elif self.device.type == "musa":
            if not torch.musa.is_available():
                raise RuntimeError(f"Configured device(s) {names}, but Torch MUSA is unavailable")
            index = self.device.index if self.device.index is not None else torch.musa.current_device()
            if not 0 <= index < torch.musa.device_count():
                raise RuntimeError(f"Configured MUSA device {self.device} is not visible")
            self.device = torch.device("musa", index)
            self.devices = [self.device]
            self.device_ids = []
            torch.musa.set_device(self.device)
            torch.backends.musa.matmul.allow_tf32 = False
            torch.backends.mudnn.allow_tf32 = False
        else:
            self.device_ids = []

    def prepare_model(self, model):
        """Place the model on the primary device and parallelize batches when requested."""
        model = model.to(self.device)
        if len(self.device_ids) > 1:
            model = torch.nn.DataParallel(
                model,
                device_ids=self.device_ids,
                output_device=self.device_ids[0],
            )
        return model

    def move_batch(self, batch):
        return batch.to(self.device)

    def inference_context(self):
        return torch.inference_mode()
