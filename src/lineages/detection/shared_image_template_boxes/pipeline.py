import torch
from transformers import AutoTokenizer

from ..components.loaders import load_configured_network, load_pretrained_local
from ..components.registry import apply_steps, bind_operation, bind_slots, configured_steps
from ..components.text_operations import batches
from ..forward_timing import measure_forward


class SharedImageTemplateBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)

    def __init__(self, record, model_path, backend):
        self.device = backend.device
        self.dtype = getattr(torch, record['request'].get('dtype', 'float32'))
        categories = [{'name': name} for name in record['request']['categories']]
        if not categories:
            raise ValueError('At least one prompt category is required')
        model = load_configured_network(model_path, record['network'], record['weights'])
        self.model = model.to(dtype=self.dtype, device=self.device).eval()
        tokenizer = load_pretrained_local(AutoTokenizer, model_path)
        text = record['text']
        encoder = getattr(self.model, text['backbone'])
        self.queries = []
        with torch.inference_mode():
            for prompts in bind_operation('preprocess', text['prompts'], inputs=('categories',))(categories):
                chunks = []
                for chunk in batches(prompts, text['chunk_size']):
                    tokens = tokenizer(chunk, padding='max_length', max_length=text['max_length'],
                                       truncation=True, return_tensors='pt').to(self.device)
                    encoded = encoder.get_text_features(**tokens)
                    chunks.append(encoded if isinstance(encoded, torch.Tensor) else encoded.pooler_output)
                self.queries.append(torch.cat(chunks))
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.stack = bind_operation('preprocess', record['batch'], inputs=('frames',), runtime=('device', 'dtype'))
        config = record['postprocess']
        self.score_steps = configured_steps('postprocess', config['score_steps'])
        self.post = bind_slots('postprocess', config['operations'], {
            'merge': (1, ()), 'select': (1, ()), 'unpad': (2, ()), 'valid': (2, ()),
            'filter': (2, ()), 'convert': (1, ()), 'scale': (2, ()), 'format': (3, ()),
        })

    def _template_logits(self, features):
        for embeddings in self.queries:
            queries = embeddings.unsqueeze(0).expand(features.shape[0], -1, -1)
            with measure_forward():
                logits, _ = self.model.class_predictor(features, queries, query_mask=None)
            yield logits

    def predict_batch(self, images, threshold):
        pixels = self.stack([apply_steps(image, self.image_steps) for image in images],
                       device=self.device, dtype=self.dtype)
        with measure_forward():
            feature_map, _ = self.model.image_embedder(pixels)
            features = feature_map.flatten(1, 2)
            boxes = self.model.box_predictor(features, feature_map)
        logits = self.post['merge'](self._template_logits(features))
        probabilities = apply_steps(logits, self.score_steps)
        detections = []
        for image, scores, candidates in zip(images, probabilities, boxes, strict=True):
            hw = image.height, image.width
            scores, queries, labels = self.post['select'](scores)
            coords = self.post['unpad'](candidates[queries].float(), hw)
            keep = self.post['valid'](coords, scores)
            keep &= self.post['filter'](scores, threshold)
            # Preserve the reference decoder's double precision for pixel coordinates.
            corners = self.post['convert'](coords[keep].cpu().double())
            detections.append(self.post['format'](self.post['scale'](corners, hw).tolist(),
                                                  scores[keep].tolist(), labels[keep].tolist()))
        return detections
