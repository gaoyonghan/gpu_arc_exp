import torch

from ..components.loaders import load_configured_network, load_pretrained_local
from ..components.registry import apply_steps, bind_operation, bind_slots, configured_steps, resolve
from ..components.text_operations import grounding_positive_map


class PromptConditionedDetection:
    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def __init__(self, record, model_path, backend):
        loader = record['components']['loader']
        if loader != 'text_detector':
            raise ValueError(f"Unsupported prompt-conditioned loader: {loader!r}")
        from transformers import AutoTokenizer

        request = record['request']
        self.categories = [{'name': name} for name in request['categories']]
        if not self.categories:
            raise ValueError('request.categories must contain at least one name')
        self.device = backend.device
        self.dtype = getattr(torch, request.get('dtype', 'float32'))
        self.tokenizer = load_pretrained_local(AutoTokenizer, model_path)
        model = load_configured_network(model_path, record['network'], record['weights']).to(dtype=self.dtype)
        self.model = model.to(self.device).eval()
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.batch = bind_operation('preprocess', record['batch'], inputs=('images', 'steps'))
        self.text = record['text']
        self.prompts = resolve('preprocess', self.text['type'])
        self.predict = bind_operation('forward', record['forward'], inputs=('model',))
        self.decode_config = record['postprocess']
        self.score_steps = configured_steps('postprocess', self.decode_config['score_steps'])
        self.select = bind_operation('postprocess', self.decode_config['select'], inputs=('scores',))
        slots = {'scores': (1, ()), 'boxes': (1, ()), 'convert': (1, ()), 'scale': (2, ()),
                 'clip': (2, ()), 'valid': (2, ()), 'filter': (2, ()), 'format': (3, ())}
        operations = self.decode_config['operations']
        if 'nms' in operations:
            slots.update(nms=(3, ()), positive=(1, ()), labels=(2, ()))
        if self.text['type'] == 'caption_spans':
            slots['project'] = (2, ())
        self.post = bind_slots('postprocess', operations, slots)

    def prepare(self, images):
        inputs = self.batch(images, self.image_steps)
        tokenize = self.tokenizer
        options = self.text['tokenizer']
        if self.text['type'] == 'caption_spans':
            caption, spans = self.prompts(self.categories)
            inputs.update(tokenize([caption] * len(images), return_tensors='pt', **options))
            projection = (caption, spans)
        else:
            tasks, classes, counts = self.prompts(self.categories, len(images))
            for prefix, strings in [('tasks', tasks), ('classes', classes)]:
                tokens = tokenize(strings, return_tensors='pt', **options)
                inputs.update({f'{prefix}_{key}': value for key, value in tokens.items()})
            inputs['classes_structure'] = torch.tensor(counts)
            projection = None
        inputs = {key: value.to(device=self.device, dtype=self.dtype if key == 'pixel_values' else value.dtype)
                  for key, value in inputs.items()}
        return inputs, ([(im.height, im.width) for im in images], projection)

    def forward(self, inputs):
        return self.predict(self.model, **inputs)

    def decode(self, outputs, context, threshold):
        sizes, projection = context
        scores = apply_steps(self.post['scores'](outputs).float(), self.score_steps)
        if projection is not None:
            positive = grounding_positive_map(self.tokenizer, *projection, scores.shape[-1], scores.device)
            scores = self.post['project'](scores, positive)
        result = []
        for candidates, boxes, hw in zip(scores, self.post['boxes'](outputs), sizes, strict=True):
            values, queries, labels = self.select(candidates)
            corners = self.post['convert'](boxes[queries].float())
            corners = self.post['scale'](corners, hw)
            if 'nms' in self.post:
                keep = self.post['positive'](values) & self.post['labels'](labels, len(self.categories))
                corners, values, labels = corners[keep], values[keep], labels[keep]
                keep = self.post['nms'](corners, values, labels)
                corners, values, labels = corners[keep], values[keep], labels[keep]
            corners = self.post['clip'](corners, hw)
            keep = self.post['valid'](corners, values) & self.post['filter'](values, threshold)
            result.append(self.post['format'](corners[keep].tolist(), values[keep].tolist(), labels[keep].tolist()))
        return result

    def predict_batch(self, images, threshold):
        inputs, context = self.prepare(images)
        outputs = self.forward(inputs)
        return self.decode(outputs, context, threshold)
