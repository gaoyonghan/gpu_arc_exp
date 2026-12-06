from ..components import postprocessors as post
from ..components.preprocessors import stack
from ..components.registry import apply_steps, configured_steps, resolve
from ..text_support import TextDetectorBase
from .operations import prepare_owl_queries, score_templates


class SharedImageTemplateBoxes(TextDetectorBase):
    def __init__(self, record, model_path, backend):
        super().__init__(record, model_path, backend)
        self.queries = prepare_owl_queries(self.processor, self.model, self.categories, self.device)
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        config = record['postprocess']
        self.score_steps = configured_steps('postprocess', config['score_steps'])
        self.select = resolve('postprocess', config['select'])
        self.unpad = config['unpad']
        self.inclusive = config['inclusive_threshold']

    def predict_batch(self, images, threshold):
        pixels = stack([apply_steps(image, self.image_steps) for image in images],
                       device=self.device, dtype=self.dtype)
        logits, boxes = score_templates(self.model, self.queries, pixels)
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
