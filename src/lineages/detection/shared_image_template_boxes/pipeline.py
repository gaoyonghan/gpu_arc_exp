import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

from ..components import postprocessors as post
from ..components.loaders import build_transformers_config, build_weighted_network, load_pretrained_local
from ..components.preprocessors import stack, template_prompts
from ..components.registry import apply_steps, configured_steps, resolve
from ..components.text_operations import batches


class SharedImageTemplateBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def __init__(self, record, model_path, backend):
        self.device = backend.device
        self.dtype = getattr(torch, record['request'].get('dtype', 'float32'))
        self.limit = record['options']['max_detections']
        categories = [{'name': name} for name in record['request']['categories']]
        if not categories:
            raise ValueError('At least one prompt category is required')
        config = build_transformers_config(record['network'])
        self.model = build_weighted_network(AutoModelForZeroShotObjectDetection, config, model_path,
                                            record['weights'], dtype=self.dtype).to(self.device).eval()
        tokenizer = load_pretrained_local(AutoTokenizer, model_path)
        text = record['text']
        encoder = getattr(self.model, text['backbone'])
        self.queries = []
        with torch.inference_mode():
            for prompts in template_prompts(categories, text['templates']):
                chunks = []
                for chunk in batches(prompts, text['chunk_size']):
                    tokens = tokenizer(chunk, padding='max_length', max_length=text['max_length'],
                                       truncation=True, return_tensors='pt').to(self.device)
                    encoded = encoder.get_text_features(**tokens)
                    chunks.append(encoded if isinstance(encoded, torch.Tensor) else encoded.pooler_output)
                self.queries.append(torch.cat(chunks))
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        config = record['postprocess']
        self.score_steps = configured_steps('postprocess', config['score_steps'])
        self.select = resolve('postprocess', config['select'])
        self.unpad = config['unpad']
        self.inclusive = config['inclusive_threshold']

    def _template_logits(self, features):
        for embeddings in self.queries:
            queries = embeddings.unsqueeze(0).expand(features.shape[0], -1, -1)
            logits, _ = self.model.class_predictor(features, queries, query_mask=None)
            yield logits

    def predict_batch(self, images, threshold):
        pixels = stack([apply_steps(image, self.image_steps) for image in images],
                       device=self.device, dtype=self.dtype)
        feature_map, _ = self.model.image_embedder(pixels)
        features = feature_map.flatten(1, 2)
        boxes = self.model.box_predictor(features, feature_map)
        logits = post.mean_template_logits(self._template_logits(features))
        probabilities = apply_steps(logits, self.score_steps)
        detections = []
        for image, scores, candidates in zip(images, probabilities, boxes, strict=True):
            hw = image.height, image.width
            scores, queries, labels = self.select(scores, self.limit)
            coords = post.unpad_square_cxcywh(candidates[queries].float(), hw, **self.unpad)
            keep = post.valid_detections(coords, scores, box_format='cxcywh')
            keep &= post.threshold_mask(scores, threshold, inclusive=self.inclusive)
            # Preserve the reference decoder's double precision for pixel coordinates.
            corners = post.convert_boxes(coords[keep].cpu().double(), source='cxcywh', target='xyxy')
            detections.append(post.detection_rows(post.scale_normalized(corners, hw).tolist(),
                                                  scores[keep].tolist(), labels[keep].tolist()))
        return detections
