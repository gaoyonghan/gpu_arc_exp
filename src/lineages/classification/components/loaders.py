"""Construct registered networks, then bind local checkpoint tensors strictly."""
from collections import OrderedDict
from contextlib import nullcontext
from hashlib import file_digest, sha256
from importlib import import_module
from importlib.resources import files
from types import ModuleType
import sys
from pathlib import Path
import re
import timm
import numpy as np
import torch
from safetensors.torch import load_file
from timm.models.swin_transformer import checkpoint_filter_fn
from torch import nn
from transformers import (AutoConfig, AutoModel, AutoModelForImageClassification, CLIPVisionConfig,
                          CLIPVisionModel, SiglipVisionConfig, SiglipVisionModel)
from transformers.dynamic_module_utils import get_class_from_dynamic_module
import h5py
from peft import LoraConfig, get_peft_model
from torchvision.models import resnet18


def read_checkpoint(directory, spec):
    if spec['type'] == 'grouped':
        tensors = {}
        for prefix, part in spec['parts'].items():
            for key, tensor in read_checkpoint(directory, part).items():
                name = prefix + key
                if name in tensors:
                    raise ValueError(f'Duplicate checkpoint tensor: {name}')
                tensors[name] = tensor
        return tensors
    path = Path(directory)
    if not (path.is_file() and path.name == spec['file']):
        path = path / spec['file']
    if spec['type'] in ('torchscript', 'verified_module'):
        # Embedded modules must match the pinned artifact before deserialization.
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
                raise ValueError(f'Checkpoint checksum mismatch: {path}')
            stream.seek(0)
            if spec['type'] == 'torchscript':
                return {'module': torch.jit.load(stream, map_location='cpu')}
            remap = nullcontext()
            if spec.get('legacy_ultralytics', False):
                temporary_modules = import_module("ultralytics.nn.tasks").temporary_modules
                remap = temporary_modules({
                    'ultralytics.yolo.utils': 'ultralytics.utils',
                    'ultralytics.yolo.v8': 'ultralytics.models.yolo',
                    'ultralytics.yolo.data': 'ultralytics.data',
                })
            with remap:
                checkpoint = torch.load(stream, weights_only=False, map_location='cpu')
        model = checkpoint[spec['module_key']].float()
        if spec.get('ema_key') in checkpoint:
            prefix = spec['ema_prefix']
            model.load_state_dict({k.removeprefix(prefix): v for k, v in checkpoint[spec['ema_key']].items() if k.startswith(prefix)}, strict=True)
        return {'module': model}
    if spec['type'] == 'vit_keras_h5':
        return read_keras_vit(path, spec['layers'])
    if 'sha256' in spec:
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
                raise ValueError(f'Checkpoint checksum mismatch: {path}')
    if spec['type'] == 'safetensors':
        data = load_file(str(path))
    elif spec['type'] == 'torch':
        allowed = ([(np.core.multiarray.scalar, 'numpy._core.multiarray.scalar'), np.dtype,
                    type(np.dtype('float64'))] if spec.get('numpy_scalar_metadata') else [])
        with torch.serialization.safe_globals(allowed):
            data = torch.load(path, map_location='cpu', weights_only=True)
    else:
        raise ValueError(f"Unknown checkpoint format: {spec['type']}")
    for key in spec.get('key_path', []):
        data = data[key]
    return data


def read_keras_vit(path, layers):
    state = {}
    with h5py.File(path, "r") as weights:
        group = next(iter(weights["vit"]))
        base = weights[f"vit/{group}/vit"]
        head = weights[f"classifier/{group}/classifier"]

        def parameter(key, data, permutation=None):
            value = torch.from_numpy(data[()])
            state[key] = value.permute(*permutation).contiguous() if permutation else value

        for key in ("cls_token", "position_embeddings"):
            parameter(f"vit.embeddings.{key}", base[f"embeddings/{key}:0"])
        projection = base["embeddings/patch_embeddings/projection"]
        parameter("vit.embeddings.patch_embeddings.projection.weight", projection["kernel:0"], (3, 2, 0, 1))
        parameter("vit.embeddings.patch_embeddings.projection.bias", projection["bias:0"])
        for index in range(layers):
            block = base[f"encoder/layer_._{index}"]
            prefix = f"vit.encoder.layer.{index}."
            for name in ("attention/attention/query", "attention/attention/key", "attention/attention/value",
                         "attention/output/dense", "intermediate/dense", "output/dense"):
                target = prefix + name.replace("/", ".")
                parameter(target + ".weight", block[name + "/kernel:0"], (1, 0))
                parameter(target + ".bias", block[name + "/bias:0"])
            for name in ("layernorm_before", "layernorm_after"):
                parameter(prefix + name + ".weight", block[name + "/gamma:0"])
                parameter(prefix + name + ".bias", block[name + "/beta:0"])
        parameter("vit.layernorm.weight", base["layernorm/gamma:0"])
        parameter("vit.layernorm.bias", base["layernorm/beta:0"])
        parameter("classifier.weight", head["kernel:0"], (1, 0))
        parameter("classifier.bias", head["bias:0"])
    return state


def hf_encoder(config, **kwargs):
    return AutoModel.from_config(AutoConfig.for_model(**config), **kwargs)


def hf_classifier(config):
    return AutoModelForImageClassification.from_config(AutoConfig.for_model(**config))


def timm_network(name, **kwargs):
    return timm.create_model(name, pretrained=False, **kwargs)


def clip_vision(config):
    return CLIPVisionModel(CLIPVisionConfig(**config))


def siglip_lora(config, lora, dtype):
    model = SiglipVisionModel(SiglipVisionConfig(**config)).to(getattr(torch, dtype))
    return get_peft_model(model, LoraConfig(**lora))


class LoRALinear(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.original = original
        self.lora_A = nn.Linear(original.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, original.out_features, bias=False)
        self.scale = alpha / rank

    def forward(self, inputs):
        return self.original(inputs) + self.lora_B(self.lora_A(inputs)) * self.scale


def timm_lora(name, target_suffix, rank, alpha, **kwargs):
    model = timm_network(name, **kwargs)
    targets = [(key, layer) for key, layer in model.named_modules()
               if isinstance(layer, nn.Linear) and key.endswith(target_suffix)]
    if not targets:
        raise ValueError(f'No linear layers matched {target_suffix!r}')
    for key, layer in targets:
        parent, _, child = key.rpartition('.')
        setattr(model.get_submodule(parent), child, LoRALinear(layer, rank, alpha))
    return model


LAYERS = {'linear': nn.Linear, 'layer_norm': nn.LayerNorm, 'gelu': nn.GELU, 'dropout': nn.Dropout, 'relu': nn.ReLU}


def sequential(layers):
    return nn.Sequential(*(LAYERS[s['type']](**s.get('kwargs', {})) for s in layers))


def named_sequential(layers):
    return nn.Sequential(OrderedDict((name, FACTORIES[s['type']](**s.get('kwargs', {}))) for name, s in layers.items()))


class PrototypeHead(nn.Linear):
    """Score unit-length class prototypes against normalized image embeddings."""

    def __init__(self, in_features, out_features, scale=1.0):
        super().__init__(in_features, out_features, bias=False)
        self.scale = scale

    def forward(self, inputs):
        return super().forward(nn.functional.normalize(inputs, dim=-1) * self.scale)


def small_image_resnet18(num_classes):
    
    model = resnet18(num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def local_auto_network(directory, model_class, config):
    """Construct the local network with parameters from the framework recipe."""
    network = get_class_from_dynamic_module(model_class, directory, local_files_only=True)
    return network(network.config_class.from_dict(config))


FACTORIES = {'hf_encoder': hf_encoder, 'prototype_head': PrototypeHead, 'hf_classifier': hf_classifier, 'timm': timm_network, 'clip_vision': clip_vision,
             'siglip_lora': siglip_lora, 'timm_lora': timm_lora, 'linear': nn.Linear,
             'sequential': sequential, 'named_sequential': named_sequential, 'small_image_resnet18': small_image_resnet18}


def local_constructor(directory, target, parameters, sources):
    """Import a pinned local network in its own package, without changing sys.path."""
    root = Path(directory).resolve()
    for name, digest in sources.items():
        with (root / name).open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Network source checksum mismatch: {name}')
    module, symbol = target.rsplit('.', 1)
    if module.replace('.', '/') + '.py' not in sources:
        raise ValueError(f'Unpinned network module: {module}')
    identity = (root, sorted(sources.items()))
    package = '_local_network_' + sha256(repr(identity).encode()).hexdigest()
    if package not in sys.modules:
        namespace = ModuleType(package)
        namespace.__path__ = [str(root)]
        sys.modules[package] = namespace
    constructor = getattr(import_module(f'{package}.{module}'), symbol)
    return constructor(**parameters)


def build_module(spec, remaining, directory=None):
    kind = spec['type']
    if kind == 'serialized_module':
        return remaining.pop('module')
    if 'source_package' in spec:
        directory = files(spec['source_package'])
    if kind == 'local_constructor':
        model = local_constructor(directory, **spec['kwargs'])
    elif kind == 'local_auto_network':
        model = local_auto_network(directory, **spec['kwargs'])
    else:
        model = FACTORIES[kind](**spec.get('kwargs', {}))
    prefix = spec.get('weights_prefix', '')
    state = {k[len(prefix):]: remaining.pop(k) for k in list(remaining) if k.startswith(prefix)}
    if spec.get('checkpoint_filter') == 'timm_swin':
        state = checkpoint_filter_fn(state, model)
    expected = model.state_dict()
    for old, new in spec.get('rename_prefixes', []):
        for key in list(state):
            if key not in expected and key.startswith(old):
                target = new + key[len(old):]
                if target in expected and target not in state:
                    state[target] = state.pop(key)
    # Older checkpoints may store an integer index rebuilt by the current network.
    derived = set(spec.get('recomputed_indices', []))
    official_rules = getattr(model, '_keys_to_ignore_on_load_unexpected', None) or ()
    buffers = dict(model.named_buffers()) if derived else {}
    for key in state.keys() - expected.keys():
        value = state[key]
        if key.rsplit('.', 1)[-1] not in derived or value.dtype not in (torch.int32, torch.int64):
            continue
        if key in buffers:
            buffer = buffers[key]
            if value.dtype == buffer.dtype and torch.equal(value, buffer):
                del state[key]
        elif any(re.fullmatch(rule, key) for rule in official_rules):
            del state[key]
    model.load_state_dict(state, strict=True)
    return model
