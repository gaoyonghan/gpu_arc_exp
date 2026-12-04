from ..contracts import Preprocessor


class HuggingFacePreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        return model_bundle.processor(images=images, return_tensors="pt")


class GrayscaleNormalizePreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        import torch
        from torchvision.transforms.functional import normalize, to_tensor
        from transformers.feature_extraction_utils import BatchFeature

        processor = model_bundle.processor
        pixels = torch.stack([to_tensor(image.convert("L")) for image in images])
        pixels = normalize(pixels, processor.image_mean, processor.image_std)
        return BatchFeature({"pixel_values": pixels})


class IdentityPreprocessor(Preprocessor):
    """Keep host-side image objects unchanged for libraries that own preprocessing."""

    def preprocess(self, images, model_bundle):
        return images

    def move_inputs(self, inputs, runtime):
        return inputs


class TimmPreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        import torch

        return torch.stack([model_bundle.transform(image) for image in images])
