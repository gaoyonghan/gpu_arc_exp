"""Collect detection forward time within a single inference run."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter


_active_timer = ContextVar("detection_forward_timer", default=None)


class ForwardTiming:
    def __init__(self, backend):
        self.seconds = 0.0
        self.calls = 0
        self.synchronizers = []
        for device in getattr(backend, "devices", ()):
            if device.type in {"mlu", "cuda"}:
                import torch
                self.synchronizers.append((getattr(torch, device.type).synchronize, device))

    @contextmanager
    def collect(self):
        token = _active_timer.set(self)
        try:
            yield
        finally:
            _active_timer.reset(token)

    def synchronize(self):
        for synchronize, device in self.synchronizers:
            synchronize(device)

    def report(self, image_count):
        if self.calls:
            print(
                f"Forward timing: total={self.seconds:.6f} s, "
                f"images={image_count}, calls={self.calls}, "
                f"mean={1000 * self.seconds / image_count:.4f} ms/image",
                flush=True,
            )


@contextmanager
def measure_forward():
    timer = _active_timer.get()
    if timer is None:
        yield
        return

    timer.synchronize()
    start = perf_counter()
    yield
    timer.synchronize()
    timer.seconds += perf_counter() - start
    timer.calls += 1
