import json

import torch
from torchvision import transforms
from transformers import SiglipImageProcessor


def siglip_pixels(path, config):
    settings = json.loads((path / 'siglip_preprocessor_config.json').read_text())
    processor = SiglipImageProcessor.from_dict(settings)
    return lambda images: processor(images=images, return_tensors='pt')['pixel_values']


def imagenet_square(path, config):
    size = config['image_size']
    transform = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return lambda images: torch.stack([transform(image) for image in images])
