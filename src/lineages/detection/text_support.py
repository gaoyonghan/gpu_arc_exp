import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer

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
        self.limit = options['max_detections']
        self.dtype = getattr(torch, record['request'].get('dtype', 'float32'))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_path, local_files_only=True, torch_dtype=self.dtype, trust_remote_code=False
        ).to(self.device).eval()

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record, model_path, backend)
