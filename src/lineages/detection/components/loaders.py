"""Local loading primitives. Factories are callables supplied by the owning lineage."""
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

    options = dict(parameters)
    model_type = options.pop('model_type')
    return AutoConfig.for_model(model_type, **options)


def read_checkpoint(path, *, mmap=False):
    """Read tensors on CPU; never fall back to executing a serialized module."""
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    return torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)


def build_weighted_network(factory, config, path, weights, *, dtype=None):
    """Use the binding protocol declared for this checkpoint."""
    if weights['binding'] == 'publisher':
        options = {'torch_dtype': dtype} if dtype is not None else {}
        return load_pretrained_local(factory, path, config=config, **options)
    if weights['binding'] != 'strict':
        raise ValueError(f"Unknown weight binding: {weights['binding']}")
    build = getattr(factory, "from_config", factory)
    model = build(config)
    bind_state_dict(model, read_checkpoint(Path(path) / weights['file']))
    return model.to(dtype=dtype) if dtype is not None else model


def extract_state_dict(checkpoint, key=None, *, fallback_to_root=False):
    if key is None or (fallback_to_root and key not in checkpoint):
        return checkpoint
    return checkpoint[key]


def strip_state_prefix(state, prefix):
    """Remove a namespace without silently overwriting a parameter."""
    stripped = {k.removeprefix(prefix): v for k, v in state.items()}
    if len(stripped) != len(state):
        raise ValueError(f'Parameter names collide after stripping {prefix!r}')
    return stripped


def bind_state_dict(model, state):
    """Strict explicit binding; HF and HubMixin can use their native policies instead."""
    model.load_state_dict(state, strict=True)
    return model


def restore_serialized_module(factory, path, *, expected_sha256):
    """Restore an explicitly trusted release using its version-matched loader.

    Supply the digest from an independently trusted manifest. A digest only
    verifies file identity; it cannot make an untrusted pickle safe.
    """
    path = Path(path).resolve(strict=True)
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f'Checkpoint checksum mismatch: {path}')
    return factory(str(path))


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
    if required_provider is not None and required_provider not in session.get_providers():
        raise RuntimeError(f'Required ONNX provider did not initialize: {required_provider}')
    return session


def read_graph_signature(session):
    def fields(nodes):
        return {node.name: {'type': node.type, 'shape': tuple(node.shape)} for node in nodes}
    return {'inputs': fields(session.get_inputs()), 'outputs': fields(session.get_outputs())}


def install_vocabulary(model, vocabulary, names):
    """Apply previously generated embeddings; does not encode or fuse the head."""
    model.set_vocab(vocabulary, names=names)
    return model


OPERATIONS = {f.__name__: f for f in (
    build_model, load_pretrained_local, read_checkpoint, extract_state_dict,
    strip_state_prefix, bind_state_dict, restore_serialized_module, prepare_module,
    open_onnx_session, read_graph_signature, install_vocabulary,
)}
