"""Pinned model constructors and transforms for the paired A100 classification runs."""
from hashlib import file_digest
from pathlib import Path
import sys

import timm
import torch
import transformers
from torchvision import transforms


def verify(path, expected):
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Asset checksum mismatch: {path}')


def load_pinned_module(directory, spec):
    directory = Path(directory)
    for name, expected in spec['assets'].items():
        verify(directory / name, expected)
    kind = spec['type']
    if kind == 'torchscript_classifier':
        return torch.jit.load(str(directory / spec['file']), map_location='cpu').float().eval()
    if kind == 'apple_aim_classifier':
        import json

        vendor = directory.parent / 'inference/vendor'
        for name, expected in spec['code_sha256'].items():
            verify(vendor / name, expected)
        sys.path.insert(0, str(vendor))
        try:
            from aim.v1.torch.models import AIMForImageClassification

            config = json.loads((directory / 'config.json').read_text())
            weights = torch.load(directory / spec['file'], map_location='cpu', weights_only=True, mmap=True)
            with torch.device('meta'):
                model = AIMForImageClassification(config)
                linear = model.head.linear
                if 'head.linear.bias' in weights and linear.bias is None:
                    model.head.linear = torch.nn.Linear(linear.in_features, linear.out_features, bias=True)
            model.load_state_dict(weights, strict=True, assign=True)
            return model.float().eval()
        finally:
            sys.path.remove(str(vendor))
    options = dict(local_files_only=True, use_safetensors=spec['file'].endswith('.safetensors'),
                   output_loading_info=True, **spec.get('model_kwargs', {}))
    if spec.get('constructor') == 'AgeGenderViTModel':
        from .paired_age_gender import AgeGenderViTModel

        constructor = AgeGenderViTModel
    else:
        constructor = getattr(transformers, spec['constructor'])
    model, info = constructor.from_pretrained(directory, **options)
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Incomplete original checkpoint loading: {info}')
    return model.float().eval()


def build_native_transform(spec, directory):
    """Use the published processor or the reference torchvision/timm settings."""
    kind = spec['type']
    settings = spec.get('kwargs', {})
    if kind == 'hf_processor':
        processor = getattr(transformers, settings['constructor']).from_pretrained(
            directory, local_files_only=True, **settings.get('options', {})
        )

        def preprocess(images):
            return processor(images=images, return_tensors='pt')['pixel_values']

        return preprocess
    if kind == 'timm_eval_transform':
        transform = timm.data.create_transform(**settings, is_training=False)
    else:
        transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def preprocess(images):
        return torch.stack([transform(image) for image in images])

    return preprocess


def paired_timm(name, pretrained_cfg, num_classes, eager):
    if eager:
        timm.layers.set_fused_attn(False)
    return timm.create_model(name, pretrained=False, num_classes=num_classes, pretrained_cfg=pretrained_cfg)
