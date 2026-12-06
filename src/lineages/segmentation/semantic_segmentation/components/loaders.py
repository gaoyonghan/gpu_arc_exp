from pathlib import Path

from ..contracts import ModelBundle


class HuggingFaceLoader:
    def load(self, model_path, options, runtime):
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoModelForSemanticSegmentation,
        )

        model_path = Path(model_path).resolve()
        processor = AutoImageProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        weights_path = model_path / "weights"
        if not weights_path.is_dir():
            weights_path = model_path
        model = AutoModelForSemanticSegmentation.from_pretrained(
            weights_path, config=config, local_files_only=True, **options
        )
        return ModelBundle(runtime.prepare_model(model).eval(), processor)
