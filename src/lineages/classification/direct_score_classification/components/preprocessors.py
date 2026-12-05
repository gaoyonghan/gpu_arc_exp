import numpy as np
import torch
from torch.nn.functional import interpolate
from torchvision.models import ResNet50_Weights
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F
from transformers.feature_extraction_utils import BatchFeature

from ..contracts import Preprocessor


class HuggingFacePreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        return model_bundle.processor(images=images, return_tensors="pt")


class GrayscaleNormalizePreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        processor = model_bundle.processor
        pixels = torch.stack([F.to_tensor(image.convert("L")) for image in images])
        pixels = F.normalize(pixels, processor.image_mean, processor.image_std)
        return BatchFeature({"pixel_values": pixels})


class IdentityPreprocessor(Preprocessor):
    """Keep host-side image objects unchanged for libraries that own preprocessing."""

    def preprocess(self, images, model_bundle):
        return images

    def move_inputs(self, inputs, runtime):
        return inputs


class ModelTransformPreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        return torch.stack([model_bundle.transform(image) for image in images])


class ResizeCenterCropPreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        processor = model_bundle.processor
        size = processor.size["height"]
        pixels = []
        for image in images:
            cropped = F.center_crop(F.resize(image, size), size)
            pixels.append(F.normalize(F.to_tensor(cropped), processor.image_mean, processor.image_std))
        return BatchFeature({"pixel_values": torch.stack(pixels)})


class GrayscaleImageProcessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        grayscale = [np.asarray(image.convert("L"))[..., None] for image in images]
        return model_bundle.processor(images=grayscale, input_data_format="channels_last", return_tensors="pt")


class ImageNetResNetPreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        transform = ResNet50_Weights.IMAGENET1K_V1.transforms()
        return BatchFeature({"pixel_values": torch.stack([transform(image) for image in images])})


class KerasCenterCropPreprocessor(Preprocessor):
    """Preserve Keras CenterCrop upsampling and the author's width-first transpose."""

    def preprocess(self, images, model_bundle):
        size = model_bundle.model.module.config.image_size if hasattr(model_bundle.model, "module") else model_bundle.model.config.image_size
        samples = []
        for image in images:
            pixels = F.pil_to_tensor(image).float()
            height, width = pixels.shape[-2:]
            if min(height, width) < size:
                side = min(height, width)
                pixels = F.center_crop(pixels, [side, side])
                pixels = interpolate(pixels[None], (size, size), mode="bilinear", align_corners=False)[0]
            else:
                pixels = F.center_crop(pixels, [size, size])
            samples.append((pixels / 127.5 - 1).transpose(-1, -2))
        return BatchFeature({"pixel_values": torch.stack(samples)})


class BicubicImageNetCrop(Preprocessor):
    """Use the 256-pixel short edge and 224-pixel center crop of the DeiT recipe."""

    def preprocess(self, images, model_bundle):
        transform = ResNet50_Weights.IMAGENET1K_V1.transforms(interpolation=InterpolationMode.BICUBIC)
        pixels = torch.stack([transform(image) for image in images])
        return BatchFeature({"pixel_values": pixels})


class EnsemblePixels(Preprocessor):
    def preprocess(self, images, model_bundle):
        return BatchFeature({
            'siglip_pixels': model_bundle.processor(images=images, return_tensors='pt').pixel_values,
            'dinov2_pixels': torch.stack([model_bundle.transform(image) for image in images]),
        })
