from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch


@contextmanager
def local_yolov5_weights(model_path):
    from yolov5.models import common
    from yolov5.utils import downloads

    weights = Path(model_path).resolve(strict=True)
    # Some yolov5-pip versions contact the Hub even for existing local weights.
    with ExitStack() as stack:
        for module in (common, downloads):
            for name in ("attempt_download_from_hub", "attempt_donwload_from_hub"):
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, return_value=None))
        yield weights
