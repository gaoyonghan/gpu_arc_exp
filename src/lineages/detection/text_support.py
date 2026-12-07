import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

class TextDetectorBase:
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
        self.processor, self.model = load_model(options, model_path, self.dtype, self.device)

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)


def load_model(spec, model_path, dtype, device):
    

    processor_kwargs = {}
    if spec["family"] == "grounding_dino":
        processor_kwargs["use_fast"] = True
    elif spec["family"] == "omdet":
        processor_kwargs["use_fast"] = False
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, **processor_kwargs)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=dtype,
        trust_remote_code=False,
    )
    model.to(device).eval()
    return processor, model


def format_rows(results, threshold):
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
