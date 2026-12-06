from pathlib import Path

import numpy as np
import onnxruntime as ort

from ...components import loaders, postprocessors as post, preprocessors as pre
from ...components.registry import apply_steps, configured_steps, resolve


class OnnxDetrBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        providers = ['CPUExecutionProvider']
        gpu = None
        if backend.device_type == 'cuda':
            gpu = next((name for name in ('CUDAExecutionProvider', 'MACAExecutionProvider')
                        if name in ort.get_available_providers()), None)
            if gpu is None:
                raise RuntimeError('No MX-compatible ONNX GPU provider')
            providers.insert(0, (gpu, {'device_id': backend.device_index}))
        session = loaders.open_onnx_session(Path(model_path) / record['options']['weight'], providers,
                                            required_provider=gpu)
        return cls(record, session)

    def __init__(self, record, session):
        self.session = session
        self.run = resolve('forward', record['components']['predictor'])
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.fixed_inputs = {name: pre.graph_mask(**spec) for name, spec in record['fixed_inputs'].items()}
        self.decode_config = record['postprocess']
        self.score_steps = configured_steps('postprocess', self.decode_config['score_steps'])
        self.select = resolve('postprocess', self.decode_config['select'])

    def prepare(self, images):
        image, = images  # This exported graph has a fixed batch dimension of one.
        pixels = pre.stack([apply_steps(image, self.image_steps)], backend='numpy')
        return {'pixel_values': pixels, **self.fixed_inputs}, (image.height, image.width)

    def forward(self, inputs):
        return self.run(self.session, inputs)

    def decode(self, outputs, hw, threshold):
        cfg = self.decode_config
        logits = post.select_graph_output(outputs, **cfg['scores_output'])[0]
        boxes = post.select_graph_output(outputs, **cfg['boxes_output'])[0]
        scores, labels = self.select(apply_steps(logits, self.score_steps))
        order = np.argsort(-scores, kind='stable')
        keep = order[post.threshold_mask(scores[order], threshold, inclusive=cfg['inclusive_threshold'])]
        corners = post.convert_boxes(boxes[keep].astype(np.float64), source=cfg['box_format'], target='xyxy')
        return [post.detection_rows(post.scale_normalized(corners, hw).tolist(), scores[keep], labels[keep])]
