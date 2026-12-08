"""Bind the four stages independently; the loader only returns the native runtime."""
from functools import partial
from pathlib import Path
import sys

from ..components.configured_yolo import decode_boxes, prepare_images
from ..components.predictors import forward
from ..components.rectangular import RectangularBatches
from ..components.ultralytics import load_ultralytics_model
from ..components.yolov5 import local_yolov5_weights


def load_runtime(kind, record, model_path, device):
    options = record.get('options', {})
    if kind == 'onnx_yolo':
        from ..components.onnx_yolo import load_graph
        return load_graph(model_path, device), None
    if kind == 'nemotron':
        from ..components.loaders import bind_checkpoint
        from ..components.nemotron_boxes import NETWORK_PARTS
        root = Path(model_path).resolve()
        # Publisher modules use absolute imports from the local model package.
        sys.path.insert(0, str(root))
        network = record['network']
        package = network['package']
        parts = network['components']
        pyramid = NETWORK_PARTS[parts['feature_pyramid']](package, network)
        head = NETWORK_PARTS[parts['head']](package, network)
        model = NETWORK_PARTS[network['assemble']](package, pyramid, head, batch_norm_eps=network['batch_norm_eps'])
        weights = record['weights']
        bind_checkpoint(model, root / weights['file'], weights)
        return model.eval().to(device), None
    if kind == 'yolov5':
        from ..components.yolov5_rect import load_rect_detector
        with local_yolov5_weights(model_path) as weights:
            return load_rect_detector(weights, device, record['weights']), None
    head = None
    if kind == 'yoloe':
        from ..components.yoloe import load_prompt_free
        native, head = load_prompt_free(model_path, record['request']['source_dir'], str(device), options)
    elif kind in ('ultralytics', 'yolov10'):
        native = load_ultralytics_model(model_path, kind, record.get('checkpoint_format')).model
    else:
        raise KeyError(f'unknown multiscale loader: {kind}')
    from ultralytics.nn.autobackend import AutoBackend
    return AutoBackend(native, device=device, fp16=options.get('half', False)).eval(), head


def bind_preprocessor(kind, model, config, device):
    if kind == 'fit_canvas':
        from ..components.nemotron_boxes import prepare
        return partial(prepare, device=device, config=config)
    if kind == 'graph_letterbox':
        from ..components.onnx_yolo import prepare
        return partial(prepare, graph=model, recipe=config)
    if kind == 'yolov5_rect':
        from ..components.yolov5_rect import prepare_batch
        return partial(prepare_batch, model=model, cfg=config)
    if kind == 'yolo_pixels':
        return partial(prepare_images, model=model, recipe=config)
    raise KeyError(f'unknown multiscale preprocessor: {kind}')


def bind_predictor(kind, model):
    if kind == 'forward_first':
        return lambda inputs: forward(model, inputs)[0]
    if kind == 'run_graph':
        from ..components.onnx_yolo import run_graph
        return partial(run_graph, model)
    if kind == 'native_forward':
        return partial(forward, model, augment=False)
    raise KeyError(f'unknown multiscale predictor: {kind}')


def bind_postprocessor(kind, record):
    recipe = record['postprocess']
    if kind == 'yolox':
        from ..components.nemotron_boxes import decode
        return partial(decode, recipe=recipe, labels=record['network']['labels'])
    if kind == 'rect_boxes':
        from ..components.yolov5_rect import decode_batch
        return partial(decode_batch, cfg=recipe)
    if kind == 'yolo_boxes':
        return partial(decode_boxes, recipe=recipe)
    raise KeyError(f'unknown multiscale postprocessor: {kind}')


class MultiscaleDetection:
    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend.device)

    def __init__(self, record, model_path, device):
        stages = record['components']
        model, self.threshold_head = load_runtime(stages['loader'], record, model_path, device)
        self.prepare = bind_preprocessor(stages['preprocessor'], model, record['preprocess'], device)
        self.forward = bind_predictor(stages['predictor'], model)
        self.decode = bind_postprocessor(stages['postprocessor'], record)
        self.batch_policy = record['batch_policy']
        if self.batch_policy == 'rectangular':
            self.order_inputs = RectangularBatches().order_inputs
        elif self.batch_policy not in ('native', 'single'):
            raise ValueError(f'unknown batch_policy: {self.batch_policy}')

    def predict_batch(self, images, threshold):
        batches = ([image] for image in images) if self.batch_policy == 'single' else (images,)
        results = []
        for batch in batches:
            inputs, geometry = self.prepare(batch)
            if self.threshold_head is not None:
                self.threshold_head.conf = threshold
            outputs = self.forward(inputs)
            results.extend(self.decode(outputs, geometry, threshold))
        return results
