from functools import partial

from ..components.configured_yolo import decode_boxes, prepare_images
from ..components.predictors import forward
from ..components.rectangular import RectangularBatches
from ..components.ultralytics import load_ultralytics_model
from ..components.yolov5 import local_yolov5_weights


class MultiscaleDetection:
    def __init__(self, prepare, predict, decode, *, single_image=False, threshold_head=None):
        self.prepare = prepare
        self.forward = predict
        self.decode = decode
        self.single_image = single_image
        self.threshold_head = threshold_head

    @classmethod
    def from_record(cls, record, model_path, backend):
        loader = record['components']['loader']
        device = backend.device
        if loader == 'nemotron':
            from ..components.nemotron_boxes import NemotronBoxes
            stages = NemotronBoxes.from_record(record, model_path, backend)
            return cls(stages.prepare, stages.forward, stages.decode, single_image=True)
        if loader == 'onnx_yolo':
            from ..components.onnx_yolo import OnnxYoloBoxes
            graph = OnnxYoloBoxes(model_path, device, record['preprocess'], record['postprocess'])
            return cls(graph.prepare, graph.forward, graph.decode, single_image=True)

        options = record.get('options', {})
        head = None
        if loader == 'yolov5':
            from ..components.yolov5_rect import load_rect_detector, prepare_batch, decode_batch
            with local_yolov5_weights(model_path) as weights:
                if record['components']['preprocessor'] == 'yolov5_rect':
                    model = load_rect_detector(weights, device, record['weights'])
                    pipeline = cls(partial(prepare_batch, model=model, cfg=record['preprocess']),
                                   partial(forward, model, augment=False), partial(decode_batch, cfg=record['postprocess']))
                    pipeline.order_inputs = RectangularBatches().order_inputs
                    return pipeline
                model = load_rect_detector(weights, device, record['weights'])
        else:
            if loader == 'yoloe':
                from ..components.yoloe import load_prompt_free
                native, head = load_prompt_free(model_path, record['request']['source_dir'], str(device), options)
            else:
                native = load_ultralytics_model(model_path, loader, record.get('checkpoint_format')).model
            from ultralytics.nn.autobackend import AutoBackend
            model = AutoBackend(native, device=device, fp16=options.get('half', False)).eval()

        pipeline = cls(partial(prepare_images, model=model, recipe=record['preprocess']),
                       partial(forward, model, augment=False), partial(decode_boxes, recipe=record['postprocess']),
                       threshold_head=head)
        if options.get('rectangular_validation'):
            pipeline.order_inputs = RectangularBatches().order_inputs
        return pipeline

    def predict_batch(self, images, threshold):
        batches = ([image] for image in images) if self.single_image else (images,)
        results = []
        for batch in batches:
            inputs, geometry = self.prepare(batch)
            if self.threshold_head is not None:
                self.threshold_head.conf = threshold
            outputs = self.forward(inputs)
            results.extend(self.decode(outputs, geometry, threshold))
        return results
