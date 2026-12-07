"""One class score vector and one normalized box per query."""
from ..components import postprocessors as post
from ..components import preprocessors as pre
from ..components.registry import apply_steps, configured_steps, resolve
from ..components.hf_network import load_hf_model


class QueryBoxDetectionLineage:
    def __init__(self, record, model_path, backend):
        self.fixed_batch = record['components']['loader'] == 'onnx_detr'
        if self.fixed_batch:
            from ..components.onnx_queries import OnnxDetrBoxes
            graph = OnnxDetrBoxes.from_record(record, model_path, backend)
            self.prepare, self.forward, self.decode = graph.prepare, graph.forward, graph.decode
            return
        self.pad_batch = record.get('pad_batch', False)
        self.model = load_hf_model(model_path, record, backend)
        self.backend = backend
        self.predict = resolve('forward', record['components']['predictor'])
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.pixel_mask = record.get('pixel_mask', True)
        self.decode_config = record['postprocess']
        self.score_steps = configured_steps('postprocess', self.decode_config['score_steps'])
        self.select = resolve('postprocess', self.decode_config['select'])

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def prepare(self, images):
        sizes = [(image.height, image.width) for image in images]
        inputs = pre.batch_pixels(images, self.image_steps, self.pixel_mask, pad_batch=self.pad_batch)
        return {k: self.backend.move_batch(v) for k, v in inputs.items()}, sizes

    def forward(self, inputs):
        return self.predict(self.model, **inputs)

    def decode(self, outputs, sizes, threshold):
        cfg = self.decode_config
        probabilities = apply_steps(post.select_output(outputs, cfg['scores_field']), self.score_steps)
        boxes = post.convert_boxes(post.select_output(outputs, cfg['boxes_field']), source=cfg['box_format'], target='xyxy')
        detections = []
        for candidates, coordinates, hw in zip(probabilities, boxes, sizes, strict=True):
            if cfg['select'] == 'topk_pairs':
                k = cfg.get('top_k', candidates.shape[0])
                scores, query, labels = self.select(candidates, k)
                coordinates = coordinates[query]
            else:
                scores, labels = self.select(candidates)
            if 'nms' in cfg:
                nms = cfg['nms']
                idx = post.class_nms(coordinates, scores, labels, nms['iou'])[:nms['limit']]
                coordinates, scores, labels = coordinates[idx], scores[idx], labels[idx]
            keep = post.threshold_mask(scores, threshold, inclusive=cfg.get('inclusive_threshold', False))
            if 'reading_order_field' in cfg:
                ranks = post.reading_order_ranks(getattr(outputs, cfg['reading_order_field'])[len(detections)])
                reading = ranks[query][keep].argsort()
            else:
                reading = slice(None)
            scores, labels = scores[keep][reading], labels[keep][reading]
            original = post.scale_normalized(coordinates[keep][reading], hw)
            order = post.rank_indices(scores, descending=True)
            detections.append(post.detection_rows(original[order].tolist(), scores[order].tolist(), labels[order].tolist()))
        return detections

    def predict_batch(self, images, threshold):
        batches = ([image] for image in images) if self.fixed_batch else (images,)
        results = []
        for batch in batches:
            inputs, geometry = self.prepare(batch)
            outputs = self.forward(inputs)
            results.extend(self.decode(outputs, geometry, threshold))
        return results
