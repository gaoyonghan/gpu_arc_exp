"""One class score vector and one normalized box per query."""
from ..components.registry import apply_steps, bind_operation, bind_slots, configured_steps
from ..components.hf_network import load_hf_model


class QueryBoxDetectionLineage:
    def __init__(self, record, model_path, backend):
        self.fixed_batch = record['components']['loader'] == 'onnx_detr'
        if self.fixed_batch:
            from ..components.onnx_queries import OnnxDetrBoxes
            graph = OnnxDetrBoxes.from_record(record, model_path, backend)
            self.prepare, self.forward, self.decode = graph.prepare, graph.forward, graph.decode
            return
        self.model = load_hf_model(model_path, record, backend)
        self.backend = backend
        self.predict = bind_operation('forward', record['forward'], inputs=('model',))
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.batch = bind_operation('preprocess', record['batch'], inputs=('images', 'steps'))
        self.decode_config = record['postprocess']
        self.score_steps = configured_steps('postprocess', self.decode_config['score_steps'])
        self.pair_selection = self.decode_config['select']['type'] == 'topk_pairs'
        self.select = bind_operation('postprocess', self.decode_config['select'],
                                     inputs=range(2 if self.pair_selection else 1))
        slots = {'scores': (1, ()), 'boxes': (1, ()), 'convert': (1, ()),
                 'filter': (2, ()), 'restore': (2, ()), 'rank': (1, ()), 'format': (3, ())}
        if 'nms_limit' in self.decode_config:
            slots['nms'] = (3, ())
        if 'reading_order' in self.decode_config['operations']:
            slots['reading_order'] = (1, ())
        self.post = bind_slots('postprocess', self.decode_config['operations'], slots)

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def prepare(self, images):
        sizes = [(image.height, image.width) for image in images]
        inputs = self.batch(images, self.image_steps)
        return {k: self.backend.move_batch(v) for k, v in inputs.items()}, sizes

    def forward(self, inputs):
        return self.predict(self.model, **inputs)

    def decode(self, outputs, sizes, threshold):
        cfg = self.decode_config
        probabilities = apply_steps(self.post['scores'](outputs), self.score_steps)
        boxes = self.post['convert'](self.post['boxes'](outputs))
        detections = []
        for candidates, coordinates, hw in zip(probabilities, boxes, sizes, strict=True):
            if self.pair_selection:
                k = cfg.get('top_k', candidates.shape[0])
                scores, query, labels = self.select(candidates, k)
                coordinates = coordinates[query]
            else:
                scores, labels = self.select(candidates)
            if 'nms' in self.post:
                idx = self.post['nms'](coordinates, scores, labels)[:cfg['nms_limit']]
                coordinates, scores, labels = coordinates[idx], scores[idx], labels[idx]
            keep = self.post['filter'](scores, threshold)
            if 'reading_order_field' in cfg:
                ranks = self.post['reading_order'](getattr(outputs, cfg['reading_order_field'])[len(detections)])
                reading = ranks[query][keep].argsort()
            else:
                reading = slice(None)
            scores, labels = scores[keep][reading], labels[keep][reading]
            original = self.post['restore'](coordinates[keep][reading], hw)
            order = self.post['rank'](scores)
            detections.append(self.post['format'](original[order].tolist(), scores[order].tolist(), labels[order].tolist()))
        return detections

    def predict_batch(self, images, threshold):
        batches = ([image] for image in images) if self.fixed_batch else (images,)
        results = []
        for batch in batches:
            inputs, geometry = self.prepare(batch)
            outputs = self.forward(inputs)
            results.extend(self.decode(outputs, geometry, threshold))
        return results
