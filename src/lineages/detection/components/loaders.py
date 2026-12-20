"""Local loading primitives. Factories are callables supplied by the owning lineage."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

# ONNX-only environments execute the NumPy operations without installing PyTorch.
if find_spec("torch") is not None:
    import torch


def build_model(factory, *args, **kwargs):
    """Construct one module; ordering several modules is the caller's job."""
    return factory(*args, **kwargs)


def load_pretrained_local(factory, path, **options):
    """Use a publisher's local model/config loader, retaining its binding semantics."""
    path = Path(path).resolve(strict=True)
    return factory.from_pretrained(str(path), local_files_only=True, **options)


def build_transformers_config(parameters):
    from transformers import AutoConfig

    options = deepcopy(parameters)
    model_type = options.pop('model_type')
    return AutoConfig.for_model(model_type, **options)


def build_detection_config(parameters):
    config = build_transformers_config(parameters)
    # The local detector checkpoint contains the backbone parameters as well.
    if hasattr(config, 'use_pretrained_backbone'):
        config.use_pretrained_backbone = False
    return config


def hf_detector(*, config):
    from transformers import AutoModelForObjectDetection

    return AutoModelForObjectDetection.from_config(build_detection_config(config))


def hf_detr_segmentation(*, config):
    from transformers import DetrForSegmentation

    return DetrForSegmentation(build_detection_config(config))


def assembled_detr(*, config):
    from .detr_network import QueryDetector

    return QueryDetector(build_detection_config(config))


def hf_prompt_detector(*, config):
    from transformers import AutoModelForZeroShotObjectDetection

    cfg = build_transformers_config(config)
    if cfg.model_type == "omdet-turbo":
        import timm
        from functools import partial
        from unittest.mock import patch
        backbone = cfg.backbone_config
        create = partial(timm.create_model, img_size=backbone.img_size,
                         always_partition=backbone.always_partition)
        with patch.object(timm, "create_model", create):
            return AutoModelForZeroShotObjectDetection.from_config(cfg)
    return AutoModelForZeroShotObjectDetection.from_config(cfg)


def load_configured_network(path, network, checkpoint):
    from .registry import bind_operation

    model = bind_operation('loader', network)()
    return bind_checkpoint(model, Path(path) / checkpoint['file'], checkpoint)


def read_checkpoint(path, *, mmap=False, numpy_scalar_metadata=False):
    """Read tensors on CPU; never fall back to executing a serialized module."""
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    if numpy_scalar_metadata:
        # The YOLOX publisher stores one NumPy float64 statistic in addition to its tensors.
        import numpy as np
        from numpy.core.multiarray import scalar
        with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype('float64'))]):
            return torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    return torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)


def build_weighted_network(factory, config, path, weights, *, dtype=None):
    """Construct the network, then execute the declared local checkpoint recipe."""
    model = build_model(getattr(factory, 'from_config', factory), config)
    bind_checkpoint(model, Path(path) / weights['file'], weights)
    return model.to(dtype=dtype) if dtype is not None else model


def bind_checkpoint(model, file, recipe):
    """Read and validate a tensor checkpoint before copying parameters to the model."""
    from .registry import bind_operation

    reader = bind_operation('loader', recipe['reader'], inputs=('file',))
    extract = bind_operation('loader', recipe['extract'], inputs=('checkpoint',))
    transforms = [bind_operation('loader', spec, inputs=('state',), runtime=('model',))
                  for spec in recipe['transforms']]
    bind = bind_operation('loader', recipe['bind'], inputs=('model', 'state'))
    state = extract(reader(file))
    for transform in transforms:
        state = transform(state, model=model)
    return bind(model, state)


def restore_tied_parameters(state, *, model):
    """An omitted key can be filled only from the very same parameter object."""
    target = model.state_dict(keep_vars=True)
    sources = {}
    result = dict(state)
    for name in target.keys() & state.keys():
        identity = id(target[name])
        if identity in sources and not torch.equal(state[name], state[sources[identity]]):
            raise ValueError(f'Conflicting values for tied parameters: {name}, {sources[identity]}')
        sources[identity] = name
    for name in target.keys() - state.keys():
        source = sources.get(id(target[name]))
        if source is not None:
            result[name] = state[source]
    return result


def drop_nonpersistent_buffers(state, *, model, names):
    """Discard legacy saved buffers only when the model reconstructs the exact tensor."""
    buffers = dict(model.named_buffers())
    persistent = model.state_dict()
    result = dict(state)
    for name in names:
        if name in result and name not in persistent:
            if name not in buffers or not torch.equal(result[name], buffers[name]):
                raise ValueError(f'Incompatible reconstructed buffer: {name}')
            del result[name]
    return result


def rf_detr_state(state, *, model):
    """Adapt original RF-DETR weights to the Transformers decoder."""
    if 'backbone.0.encoder.encoder.embeddings.cls_token' not in state:
        return state
    result = {}
    for name, value in state.items():
        if '.self_attn.in_proj_' in name:
            base, suffix = name.split('in_proj_')
            for proj, tensor in zip('qkv', value.chunk(3, dim=0), strict=True):
                result[base + proj + '_proj.' + suffix] = tensor
        else:
            result[name] = value
    rules = [
        (r'^backbone[.]0[.]encoder[.]encoder[.]', 'model.backbone.backbone.'),
        (r'^backbone[.]0[.]projector[.]stages[.]0[.]0[.]', 'model.backbone.projector.projector_layer.'),
        (r'^backbone[.]0[.]projector[.]stages[.]0[.]1[.]', 'model.backbone.projector.layer_norm.'),
        (r'[.]cv1[.]', '.conv1.'), (r'[.]cv2[.]', '.conv2.'),
        (r'[.]bn[.]', '.norm.'), (r'[.]m[.]', '.bottlenecks.'),
        (r'^refpoint_embed[.]', 'model.reference_point_embed.'),
        (r'^query_feat[.]', 'model.query_feat.'),
        (r'^transformer[.]', 'model.'),
        (r'[.]self_attn[.]out_proj[.]', '.self_attn.o_proj.'),
        (r'[.]decoder[.]norm[.]', '.decoder.layernorm.'),
        (r'[.]linear1[.]', '.mlp.fc1.'), (r'[.]linear2[.]', '.mlp.fc2.'),
        (r'(?<=layers[.][0-9])[.]norm1[.]', '.self_attn_layer_norm.'),
        (r'(?<=layers[.][0-9])[.]norm2[.]', '.cross_attn_layer_norm.'),
        (r'[.]norm3[.]', '.layer_norm.'),
    ]
    return rename_state_keys(result, model=model, rules=rules)


def rename_state_keys(state, *, model, rules):
    """Map old module paths only when the exact original path is absent in this runtime."""
    import re

    target = model.state_dict()
    result = {}
    for name, value in state.items():
        key = name
        if name not in target:
            for pattern, replacement in rules:
                key = re.sub(pattern, replacement, key)
        if key in result:
            raise ValueError(f'Checkpoint keys collide at {key}')
        result[key] = value
    return result


def extract_state_dict(checkpoint, key=None, *, fallback_to_root=False):
    if key is None or (fallback_to_root and key not in checkpoint):
        return checkpoint
    return checkpoint[key]


def strip_state_prefix(state, prefix, *, model=None):
    """Remove a namespace without silently overwriting a parameter."""
    stripped = {k.removeprefix(prefix): v for k, v in state.items()}
    if len(stripped) != len(state):
        raise ValueError(f'Parameter names collide after stripping {prefix!r}')
    return stripped


def bind_state_dict(model, state):
    """Strict binding includes each module’s own checkpoint-migration hooks."""
    model.load_state_dict(state, strict=True)
    return model


def restore_serialized_module(factory, path, *, expected_sha256):
    """Restore an explicitly trusted release using its version-matched loader.

    Supply the digest from an independently trusted manifest. A digest only
    verifies file identity; it cannot make an untrusted pickle safe.
    """
    return factory(str(verify_artifact(path, expected_sha256)))


def verify_artifact(path, expected_sha256):
    path = Path(path).resolve(strict=True)
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f'Checkpoint checksum mismatch: {path}')
    return path


def prepare_module(model, runtime, *, dtype=None):
    if dtype is not None:
        model = model.to(dtype=dtype)
    return runtime.prepare_model(model.eval())


def open_onnx_session(path, providers, *, required_provider=None):
    """Use caller-ordered ORT providers and options (including device_id)."""
    import onnxruntime as ort
    if not providers:
        raise ValueError('Specify at least one execution provider')
    session = ort.InferenceSession(str(Path(path).resolve(strict=True)), providers=providers)
    if required_provider is not None:
        if required_provider not in session.get_providers():
            raise RuntimeError(f'Required ONNX provider did not initialize: {required_provider}')
        session.disable_fallback()
    return session


def read_graph_signature(session):
    def fields(nodes):
        return {node.name: {'type': node.type, 'shape': tuple(node.shape)} for node in nodes}
    return {'inputs': fields(session.get_inputs()), 'outputs': fields(session.get_outputs())}


def install_vocabulary(model, vocabulary, names):
    """Apply previously generated embeddings; does not encode or fuse the head."""
    model.set_vocab(vocabulary, names=names)
    return model


from .ultralytics import build_yolov10


OPERATIONS = {f.__name__: f for f in (
    hf_detector, hf_detr_segmentation, assembled_detr, hf_prompt_detector,
    build_yolov10, build_model, build_transformers_config, load_pretrained_local, read_checkpoint, extract_state_dict,
    rf_detr_state, restore_tied_parameters, drop_nonpersistent_buffers, rename_state_keys,
    strip_state_prefix, bind_state_dict, restore_serialized_module, prepare_module,
    open_onnx_session, read_graph_signature, install_vocabulary,
)}


def load_rect_detector(weights, device, recipe):
    """Restore the verified YOLOv5 serialized detector with its required globals."""
    from yolov5.models.common import DetectMultiBackend, Bottleneck, C3, Concat, Conv, SPPF
    from yolov5.models.yolo import Detect, DetectionModel

    nn = torch.nn
    modules = [set, nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d,
               nn.MaxPool2d, nn.Upsample, Bottleneck, C3, Concat, Conv, SPPF, Detect, DetectionModel]

    if recipe.get('legacy_yolo_modules'):
        modules.extend((cls, 'models.common.' + cls.__name__)
                       for cls in (Bottleneck, C3, Concat, Conv, SPPF))
        modules.extend([(DetectionModel, 'models.yolo.Model'), (Detect, 'models.yolo.Detect')])

    def load(path):
        with torch.serialization.safe_globals(modules):
            return DetectMultiBackend(path, device=device, fp16=recipe['half'] and device.type == 'cuda')

    return restore_serialized_module(load, weights, expected_sha256=recipe['sha256'])


def yolox_pafpn(package, network):
    from importlib import import_module
    ctor = import_module(f'{package}.yolox.yolo_pafpn').YOLOPAFPN
    return ctor(network['depth'], network['width'], in_channels=network['in_channels'], act=network['act'])


def yolox_head(package, network):
    from importlib import import_module
    ctor = import_module(f'{package}.yolox.yolo_head').YOLOXHead
    return ctor(len(network['labels']), network['width'], in_channels=network['in_channels'], act=network['act'])


def assemble_yolox(package, pyramid, head, *, batch_norm_eps):
    from importlib import import_module
    model = import_module(f'{package}.yolox.yolox').YOLOX(pyramid, head)
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eps = batch_norm_eps
    return model


def load_yolo_graph(path, backend):
    """Open a graph and expose its fixed input contract to preprocessing."""
    from types import SimpleNamespace
    import numpy as np

    session = backend.open_session(path)
    signature = read_graph_signature(session)
    (input_name, field), = signature['inputs'].items()
    batch, channels, height, width = field['shape']
    if (batch, channels) != (1, 3) or not all(isinstance(s, int) for s in (height, width)):
        raise ValueError(f'Expected a fixed 1×3×H×W graph input, got {field["shape"]}')
    dtype = {'tensor(float16)': np.float16, 'tensor(float)': np.float32}[field['type']]
    return SimpleNamespace(session=session, input_name=input_name, canvas=(height, width), dtype=dtype)
