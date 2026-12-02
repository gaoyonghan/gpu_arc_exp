from pathlib import Path

from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.families.classification import ImageClassifierAdapter


class HuggingFaceImageClassifier(ImageClassifierAdapter):
    """Hugging Face image-classification lineage using the Auto* model contract."""

    def __init__(self, processor, model):
        self.processor = processor
        self.model = model

    @classmethod
    def load(cls, model_record, runtime):
        options = model_record.get("options", {})
        model_source = model_record.get("model_path") or model_record["model_id"]
        cache_dir = model_record.get("cache_dir")
        local_options = {
            "local_files_only": options.get("local_files_only", True),
        }
        if cache_dir and not Path(model_source).is_dir():
            local_options["cache_dir"] = cache_dir
        processor = AutoImageProcessor.from_pretrained(model_source, **local_options)
        model_options = dict(local_options)
        if "use_safetensors" in options:
            model_options["use_safetensors"] = options["use_safetensors"]
        model = AutoModelForImageClassification.from_pretrained(model_source, **model_options)
        model = runtime.prepare_model(model)
        model.eval()
        return cls(processor, model)

    def preprocess(self, images):
        return self.processor(images=images, return_tensors="pt")

    def forward(self, inputs):
        return self.model(**inputs).logits

    def decode(self, logits, top_k):
        scores, class_ids = logits.softmax(dim=-1).topk(min(top_k, logits.shape[-1]), dim=-1)
        return [
            [
                {"class_id": int(class_id), "score": float(score)}
                for class_id, score in zip(row_ids, row_scores)
            ]
            for row_scores, row_ids in zip(scores.cpu(), class_ids.cpu())
        ]
