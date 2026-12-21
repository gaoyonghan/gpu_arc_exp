"""Construct networks from local resources."""

import sys
from hashlib import sha256
from importlib import import_module, util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import torch
import transformers
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.torch import load_file
from transformers import (
    SegformerConfig,
    SegformerForSemanticSegmentation,
    ViTConfig,
    ViTModel,
)

from src.runtime.tensorflow_backend import tf

try:
    from natten import functional
except ImportError:
    functional = None

try:
    import tf_keras
except ImportError:
    tf_keras = None


def resolve(path):
    module, name = path.rsplit(".", 1)
    return getattr(import_module(module), name)


def _register_package(path, alias):
    # Upstream projects use absolute imports. Keep each in its own namespace.
    if alias in sys.modules:
        if Path(sys.modules[alias].__file__).parent.resolve() != path.resolve():
            raise ValueError(f"Conflicting local package {alias}")
        return
    spec = util.spec_from_file_location(
        alias, path / "__init__.py", submodule_search_locations=[str(path)]
    )
    module = util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[alias]
        raise


def hf_network(path, checkpoint, config, model_class, config_class=None, **options):
    if config_class:
        config = getattr(transformers, config_class).from_dict(config)
    else:
        config = transformers.AutoConfig.for_model(**config)
        options["use_safetensors"] = checkpoint["type"] == "safetensors"
    model, info = getattr(transformers, model_class).from_pretrained(
        path, config=config, local_files_only=True, output_loading_info=True, **options
    )
    _check_checkpoint(config.model_type, info)
    return model


def _check_checkpoint(model_type, info):
    missing = set(info.get("missing_keys", ()))
    unexpected = set(info.get("unexpected_keys", ()))
    if model_type == "dpt":
        # The first fusion block has no residual input to this unused branch.
        missing = {
            name
            for name in missing
            if not name.startswith("neck.fusion_stage.layers.0.residual_layer1.")
        }
    if model_type in {"mask2former", "maskformer", "oneformer"}:
        # Swin exports stage-specific features here. These final layernorms
        # and the older non-trainable position-index buffers are unused.
        missing = {
            name
            for name in missing
            if not name.endswith((".swin.layernorm.weight", ".swin.layernorm.bias"))
        }
        unexpected = {
            name for name in unexpected if not name.endswith(".relative_position_index")
        }
    if missing or unexpected or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(
            f"Checkpoint differs from the recipe network: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}, mismatched={info.get('mismatched_keys')}"
        )


def read_checkpoint(path, checkpoint):
    if checkpoint["type"] == "safetensors":
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=checkpoint.get("mmap", False),
        )
    if key := checkpoint.get("key"):
        state = state.get(key, state) if checkpoint.get("optional_key") else state[key]
    prefix = checkpoint.get("prefix")
    if prefix and (
        not checkpoint.get("optional_prefix")
        or any(k.startswith(prefix) for k in state)
    ):
        state = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
    return state


def local_constructor(
    path,
    checkpoint,
    root,
    runtime,
    *,
    factory=None,
    arguments=None,
    config_class=None,
    from_config=False,
    registration=None,
    source_dir=None,
    package=None,
    processor=None,
    model_config=None,
    bpe=None,
    **kwargs,
):

    if source_dir:
        # Model directories can contain dots, hyphens or local release numbers.
        source = (root / source_dir).resolve()
        alias = "_weights_" + sha256(str(source).encode()).hexdigest()[:16]
        if alias not in sys.modules:
            module = ModuleType(alias)
            module.__path__ = [str(source)]
            sys.modules[alias] = module
        factory = f"{alias}.{factory}"
        if config_class:
            config_class = f"{alias}.{config_class}"
    if registration:
        import_module(registration)
    if package:
        alias = "_seg_" + package
        _register_package(root / "weights" / package, alias)
        if factory:
            factory = f"{alias}.{factory}"
    builder = resolve(factory) if factory else None
    params = dict(arguments or {})
    kind = checkpoint["type"]
    if kind == "lightning":
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        args = dict(state["hyper_parameters"]["model_args"])
        args.pop("backbone_pretrained_cfg_overlay", None)
        args.update(params)
        del state
        return builder.load_from_checkpoint(
            str(path), map_location="cpu", model_args=args
        )
    if "config" in params:
        config = resolve(config_class) if config_class else builder.config_class
        params["config"] = config.from_dict(params["config"])
    if kind == "pretrained":
        model, info = builder.from_pretrained(
            path, local_files_only=True, output_loading_info=True, **params
        )
        _check_checkpoint(factory, info)
        return model
    if model_config:
        model = instantiate(OmegaConf.load(root / model_config).model, **kwargs)
    elif bpe:
        if runtime.device.type != "cuda":
            raise RuntimeError(
                "The image prompt processor requires a CUDA device with bfloat16 support"
            )
        with torch.cuda.device(runtime.device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA bfloat16 support required")
            model = builder(
                bpe_path=str(root / bpe), device="cpu", load_from_HF=False, **params
            )
    else:
        model = builder._from_config(**params) if from_config else builder(**params)
    model.load_state_dict(
        read_checkpoint(path, checkpoint), strict=checkpoint.get("strict", True)
    )
    if processor:
        return resolve(f"{alias}.{processor}")(
            runtime.prepare_model(model.eval()),
            device=str(runtime.device),
            confidence_threshold=0.0,
        )
    return model


def load_pixel_model(weights, config):
    config = SegformerConfig.from_dict(config)
    config.num_labels = 1
    config.id2label = {0: "tampered"}
    config.label2id = {"tampered": 0}
    state = torch.load(weights / "px_model.pth", map_location="cpu", weights_only=True)
    state = {key.removeprefix("segformer."): value for key, value in state.items()}
    # Let Transformers migrate the published legacy SegFormer keys for its current implementation.
    with TemporaryDirectory(prefix="vaas-segformer-") as directory:
        torch.save(state, Path(directory) / "pytorch_model.bin")
        model, info = SegformerForSemanticSegmentation.from_pretrained(
            directory, config=config, local_files_only=True, output_loading_info=True
        )
    regular = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    if any(info.get(key) for key in regular):
        raise RuntimeError(f"Incomplete VAAS pixel checkpoint load: {info}")
    return model


def load_feature_model(weights, config):
    checkpoint = weights / "backbones" / "google-vit-base-patch16-224"
    config = ViTConfig.from_dict(config)
    model, info = ViTModel.from_pretrained(
        checkpoint,
        config=config,
        add_pooling_layer=False,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    if any(
        info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")
    ) or set(info["unexpected_keys"]) - {"classifier.bias", "classifier.weight"}:
        raise RuntimeError(f"Incomplete VAAS feature checkpoint load: {info}")
    return model


class CompositeNetwork:
    def __init__(self, checkpoint, runtime, pixel_config, feature_config):
        self.pixel = runtime.prepare_model(
            load_pixel_model(checkpoint, pixel_config)
        ).eval()
        self.feature = runtime.prepare_model(
            load_feature_model(checkpoint, feature_config)
        ).eval()
        stats = torch.load(
            checkpoint / "ref_stats.pth", map_location="cpu", weights_only=True
        )
        self.mean = float(torch.as_tensor(stats["mu_ref"]).item())
        self.deviation = float(torch.as_tensor(stats["sigma_ref"]).item())
        if self.deviation <= 0:
            raise ValueError("VAAS reference deviation must be positive")

    def __call__(self, pixels):
        logits = self.pixel(pixels).logits
        attentions = self.feature(pixels, output_attentions=True).attentions
        return logits, attentions, pixels.shape[-2:], self.mean, self.deviation


def configure_dinat():
    """Provide the NATTEN operation names required by DiNAT."""
    if functional is None:
        raise ImportError("DiNAT requires a compatible installation of natten")
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.backends.cudnn.version()

    if not hasattr(functional, "natten2dqkrpb"):

        def qk(query, key, rpb, kernel_size, dilation):
            return functional.na2d_qk(
                query, key, kernel_size=kernel_size, dilation=dilation, rpb=rpb
            )

        functional.natten2dqkrpb = qk
    if not hasattr(functional, "natten2dav"):

        def av(attention, value, kernel_size, dilation):
            return functional.na2d_av(
                attention, value, kernel_size=kernel_size, dilation=dilation
            )

        functional.natten2dav = av


def load_model(spec, model_path, runtime):
    checkpoint = spec["checkpoint"]
    path = model_path / checkpoint["file"]
    network = spec["network"]
    kind = network["type"]
    opts = network.get("kwargs", {})
    for name, digest in network.get("sources", {}).items():
        if sha256((model_path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Network source checksum mismatch: {name}")
    if spec.get("environment") == "dinat":
        configure_dinat()
    if kind == "onnx_graph":
        return runtime.load_session(str(path), **opts)
    if kind in ("keras", "tensorflow_saved_model"):
        if tf is None:
            raise ImportError("The TensorFlow backend requires tensorflow")
        if kind == "keras" and tf_keras is None:
            raise ImportError("Keras checkpoints require tf_keras")
        if str(runtime.device).startswith("cuda"):
            index = int(str(runtime.device).partition(":")[2] or "0")
            if index >= len(tf.config.list_logical_devices("GPU")):
                raise RuntimeError(f"TensorFlow cannot initialize GPU {index}")
        with runtime.inference_context():
            if kind == "keras":
                return tf_keras.models.load_model(path, **opts)
            return tf.saved_model.load(str(path)).signatures[opts["signature"]]
    if kind == "composite":
        return CompositeNetwork(path, runtime, **opts)
    if kind == "hf_network":
        model = hf_network(path, checkpoint, **opts)
    elif kind == "torchscript":
        model = torch.jit.load(str(path), map_location="cpu")
    elif kind == "local_constructor":
        model = local_constructor(path, checkpoint, model_path, runtime, **opts)
        if opts.get("processor"):
            return model
    else:
        raise ValueError(f"Unknown network type {kind}")
    if spec["forward"].get("fp16_cuda") and runtime.device.type == "cuda":
        model = model.half()
    return runtime.prepare_model(model.eval())
