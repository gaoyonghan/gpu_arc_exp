from transformers import CLIPImageProcessor


class ClipPixels:
    def __init__(self, model_path):
        self.processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)

    def __call__(self, images):
        return self.processor(images=images, return_tensors="pt").pixel_values
