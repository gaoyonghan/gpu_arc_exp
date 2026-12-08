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


import functools as _ft_functools
import json as _ft_json
import math as _ft_math
import os as _ft_os
import sys as _ft_sys
import tempfile as _ft_tempfile
import time as _ft_time
from contextlib import contextmanager as _ft_contextmanager
from pathlib import Path as _FTPath


class ForwardTiming:
    """Synchronized forward calls only; nested calls are counted once."""

    def __init__(self, device="cpu", sync=None, clock=None):
        self.device = str(device)
        self.seconds = 0.0
        self.depth = 0
        self.active = True
        self._sync = sync
        self._clock = clock or _ft_time.perf_counter
        self._wrapped = []

    def synchronize(self):
        if self._sync is not None:
            self._sync()
        elif self.device.startswith("cuda"):
            torch = _ft_sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

    @_ft_contextmanager
    def forward(self):
        if not self.active or self.depth:
            yield
            return
        self.synchronize()
        start = self._clock()
        self.depth += 1
        try:
            yield
            self.synchronize()
            self.seconds += self._clock() - start
        finally:
            self.depth -= 1

    def call(self, function, *args, **kwargs):
        with self.forward():
            return function(*args, **kwargs)

    def watch(self, owner, name="forward"):
        original = getattr(owner, name)

        @_ft_functools.wraps(original)
        def measured(*args, **kwargs):
            return self.call(original, *args, **kwargs)

        self._wrapped.append((owner, name, original))
        setattr(owner, name, measured)

    def close(self):
        for owner, name, original in reversed(self._wrapped):
            setattr(owner, name, original)
        self._wrapped.clear()


def _ft_validate(seconds, count):
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("Timing requires a positive integer sample count")
    seconds = float(seconds)
    if not _ft_math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid forward latency")
    return {
        "total_latency_s": seconds,
        "sample_count": count,
        "avg_latency_ms": seconds * 1000.0 / count,
    }


def _ft_atomic(path, value):
    path = _FTPath(path)
    (fd, temporary) = _ft_tempfile.mkstemp(
        prefix="." + path.name + ".", dir=path.parent
    )
    try:
        with _ft_os.fdopen(fd, "w", encoding="utf-8") as stream:
            _ft_json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            _ft_os.fsync(stream.fileno())
        _ft_os.replace(temporary, path)
    finally:
        if _ft_os.path.exists(temporary):
            _ft_os.unlink(temporary)


class TimingJournal:
    """Store one timing entry per completed inference unit."""

    def __init__(self, path):
        self.path = _FTPath(path)
        self.units = _ft_json.loads(self.path.read_text()) if self.path.exists() else {}

    def put(self, key, seconds, count):
        self.units[str(key)] = _ft_validate(seconds, count)
        _ft_atomic(self.path, self.units)

"""Scope native source imports to one model worker."""

import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def native_source_path(root, package=None):
    root = Path(root).resolve()
    if package:
        for name, module in tuple(sys.modules.items()):
            if name == package or name.startswith(package + "."):
                origin = getattr(module, "__file__", None)
                if not origin or not Path(origin).resolve().is_relative_to(root):
                    raise RuntimeError(
                        f"{package} is loaded from another model; use a separate worker"
                    )
    previous = list(sys.path)
    existing_modules = set(sys.modules)
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path[:] = previous
        # Release only modules imported by this scope from its native source.
        # Framework packages and modules belonging to an outer session stay loaded.
        for name in set(sys.modules) - existing_modules:
            origin = getattr(sys.modules[name], "__file__", None)
            if origin and Path(origin).resolve().is_relative_to(root):
                del sys.modules[name]
