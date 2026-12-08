import torch

from ..components import postprocessors as post
from ..components import preprocessors as pre
from ..components.loaders import build_transformers_config, build_weighted_network, load_pretrained_local
from ..components.registry import apply_steps, configured_steps, resolve
from ..components.text_operations import grounding_positive_map


class PromptConditionedDetection:
    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def __init__(self, record, model_path, backend):
        loader = record['components']['loader']
        if loader != 'text_detector':
            raise ValueError(f"Unsupported prompt-conditioned loader: {loader!r}")
        from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

        request = record['request']
        self.categories = [{'name': name} for name in request['categories']]
        if not self.categories:
            raise ValueError('request.categories must contain at least one name')
        self.device = backend.device
        self.dtype = getattr(torch, request.get('dtype', 'float32'))
        self.tokenizer = load_pretrained_local(AutoTokenizer, model_path)
        model = build_weighted_network(AutoModelForZeroShotObjectDetection,
                                       build_transformers_config(record['network']), model_path,
                                       record['weights'], dtype=self.dtype)
        self.model = model.to(self.device).eval()
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.pixel_mask = record['pixel_mask']
        self.text = record['text']
        self.prompts = resolve('preprocess', self.text['type'])
        self.predict = resolve('forward', record['components']['predictor'])
        self.decode_config = record['postprocess']
        self.score_steps = configured_steps('postprocess', self.decode_config['score_steps'])
        self.select = resolve('postprocess', self.decode_config['select'])

    def prepare(self, images):
        inputs = pre.batch_pixels(images, self.image_steps, self.pixel_mask)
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
        cfg = self.decode_config
        scores = apply_steps(post.select_output(outputs, cfg['scores_field']).float(), self.score_steps)
        if projection is not None:
            positive = grounding_positive_map(self.tokenizer, *projection, scores.shape[-1], scores.device)
            scores = post.project_token_scores(scores, positive)
        result = []
        for candidates, boxes, hw in zip(scores, post.select_output(outputs, cfg['boxes_field']), sizes, strict=True):
            values, queries, labels = self.select(candidates, cfg['top_k'], sorted=cfg['sorted'])
            corners = post.convert_boxes(boxes[queries].float(), source=cfg['box_format'], target='xyxy')
            corners = post.scale_normalized(corners, hw)
            if 'nms_iou' in cfg:
                keep = (values > 0) & (labels < len(self.categories))
                corners, values, labels = corners[keep], values[keep], labels[keep]
                keep = post.class_nms(corners, values, labels, cfg['nms_iou'])
                corners, values, labels = corners[keep], values[keep], labels[keep]
            corners = post.clip_xyxy(corners, hw)
            keep = post.valid_detections(corners, values) & (values >= threshold)
            result.append(post.detection_rows(corners[keep].tolist(), values[keep].tolist(), labels[keep].tolist()))
        return result

    def predict_batch(self, images, threshold):
        inputs, context = self.prepare(images)
        outputs = self.forward(inputs)
        return self.decode(outputs, context, threshold)
