import torch

from . import operations as ops


class TextBoxDetection:
    def __init__(self, record, model_path, backend):
        if len(backend.devices) != 1:
            raise ValueError('Text box detector requires one device per process')
        self.device = backend.device
        options = record['options']
        names = record['request'].get('categories')
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError('request.categories must contain ordered category names')
        self.categories = [{'name': name} for name in names]
        self.ids = list(range(len(names)))
        self.limit = options['max_detections']
        self.family = options['family']
        self.dtype = getattr(torch, record['request'].get('dtype', 'float32'))
        self.processor, self.model = ops.load_model(options, model_path, self.dtype, self.device)

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def prepare(self, images):
        sizes = [{'width': im.width, 'height': im.height, 'id': i} for i, im in enumerate(images)]
        if self.family == 'grounding_dino':
            caption, spans = ops.build_grounding_caption(self.categories)
            inputs = self.processor(images=images, text=[caption] * len(images), return_tensors='pt')
            context = (sizes, caption, spans)
        else:
            labels = [ops.dino_label(category['name']) for category in self.categories]
            if len(images) == 1:
                text = labels
                inputs = self.processor(images[0], text=text, return_tensors='pt')
            else:
                text = [labels for _ in images]
                inputs = self.processor(images=images, text=text, return_tensors='pt')
            context = (sizes, labels, text)
        return ops.move_inputs(inputs, self.device, self.dtype), context

    def forward(self, inputs):
        return self.model(**inputs)

    def decode(self, outputs, context, threshold):
        decode = ops.decode_dino if self.family == 'grounding_dino' else ops.decode_omdet
        rows = decode(self.processor, outputs, *context, self.ids, self.limit)
        return _format_rows(rows, threshold)


def _format_rows(results, threshold):
    boxes = []
    for result in results:
        rows = []
        for detection in result:
            if detection['score'] < threshold:
                continue
            x, y, w, h = detection['bbox']
            rows.append({'bbox_xyxy': [x, y, x+w, y+h], 'class_id': detection['category_id'],
                         'score': detection['score']})
        boxes.append(rows)
    return boxes


class SharedImageTemplateBoxes(TextBoxDetection):
    def __init__(self, record, model_path, backend):
        super().__init__(record, model_path, backend)
        self.queries = ops.prepare_owl_queries(self.processor, self.model, self.categories, self.device)

    def predict_batch(self, images, threshold):
        sizes = [{'width': im.width, 'height': im.height, 'id': i} for i, im in enumerate(images)]
        rows = ops.infer_owl_batch(self.processor, self.model, self.queries, images, sizes,
                                   self.ids, self.dtype, self.device, self.limit)
        return _format_rows(rows, threshold)
