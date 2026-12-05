import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import timm
import torch
import transformers
from safetensors.torch import load_file
from timm.data import create_transform, resolve_data_config
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet18
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification, ViTImageProcessor

from ..contracts import ModelLoader

try:
    import h5py
except ModuleNotFoundError as error:
    if error.name != "h5py":
        raise
    h5py = None

try:
    from ultralytics import YOLO
except ModuleNotFoundError as error:
    if error.name != "ultralytics":
        raise
    YOLO = None


@dataclass
class HuggingFaceModelBundle:
    processor: object
    model: object


class HuggingFaceLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(model_path, local_files_only=True, **options)
        model = runtime.prepare_model(model)
        model.eval()
        return HuggingFaceModelBundle(processor=processor, model=model)


class SpiderLoader(ModelLoader):
    """Load the checkpoint into the SPIDER architecture defined in the local snapshot."""

    def load(self, model_path, options, runtime):
        processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        model = transformers.AutoModel.from_config(config, trust_remote_code=True)
        model.load_state_dict(load_file(str(Path(model_path) / "model.safetensors")), strict=True)
        return HuggingFaceModelBundle(processor=processor, model=runtime.prepare_model(model.eval()))


class UltralyticsLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        if len(runtime.devices) > 1:
            raise ValueError("Ultralytics classification currently supports one device")

        weight_path = Path(model_path)
        if not weight_path.is_file():
            raise FileNotFoundError(f"Ultralytics checkpoint not found: {weight_path}")

        if YOLO is None:
            raise RuntimeError("UltralyticsLoader requires ultralytics")

        return YOLO(str(weight_path))


@dataclass
class TensorModelBundle:
    model: object
    transform: object


class TimmLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        config = json.loads((root / "config.json").read_text())
        model = timm.create_model(
            config["architecture"], pretrained=True, num_classes=config["num_classes"],
            pretrained_cfg=config["pretrained_cfg"],
            pretrained_cfg_overlay={"file": str(root / "model.safetensors")},
        )
        transform = create_transform(**resolve_data_config({}, model=model), is_training=False)
        return TensorModelBundle(runtime.prepare_model(model.eval()), transform)


class EnotCheckpointLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        # This published checkpoint embeds a Python model. Verify its identity before unpickling.
        with Path(model_path).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != options["sha256"]:
                raise ValueError("ENOT checkpoint does not match the registered SHA-256")
            source.seek(0)
            checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        model = checkpoint["model_ckpt"]
        if "model_ema" in checkpoint:
            state = {key.removeprefix("module."): value for key, value in checkpoint["model_ema"].items()
                     if key.startswith("module.")}
            model.load_state_dict(state)
        transform = ResNet50_Weights.IMAGENET1K_V1.transforms()
        return TensorModelBundle(runtime.prepare_model(model.eval()), transform)


class ExplicitProcessorLoader(ModelLoader):
    """Load HF weights that were distributed without their image processor."""

    def load(self, model_path, options, runtime):
        processor = ViTImageProcessor(**options.get("processor", {}))
        model = AutoModelForImageClassification.from_pretrained(model_path, local_files_only=True)
        return HuggingFaceModelBundle(processor, runtime.prepare_model(model.eval()))


class LegacyTimmLoader(ModelLoader):
    """Read a standalone timm checkpoint, including older flat data configs."""

    def load(self, model_path, options, runtime):
        root = Path(model_path)
        config = json.loads((root / "config.json").read_text())
        model = timm.create_model(options.get("architecture") or config["architecture"],
                                  num_classes=options.get("num_classes") or config["num_classes"],
                                  checkpoint_path=str(root / options["checkpoint"]))
        if "square_size" in options:
            transform = transforms.Compose([transforms.Resize((options["square_size"],) * 2),
                                            transforms.ToTensor(), transforms.Normalize(options["mean"], options["std"])])
        else:
            transform = create_transform(**resolve_data_config(config, model=model), is_training=False)
        return TensorModelBundle(runtime.prepare_model(model.eval()), transform)


class CifarResNetLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        config = json.loads((root / "config.json").read_text())
        model = resnet18(num_classes=config["num_classes"])
        model.conv1 = torch.nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()
        model.load_state_dict(torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True))
        transform = transforms.Compose([transforms.Resize(tuple(config["input_size"][1:])), transforms.ToTensor(),
                                        transforms.Normalize(config["mean"], config["std"])])
        return TensorModelBundle(runtime.prepare_model(model.eval()), transform)


class MambaVisionLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        # The published checkpoint supplies its own MambaVision modeling module.
        model = AutoModelForImageClassification.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        cfg = model.config
        transform = create_transform(input_size=(3, options["size"], options["size"]), is_training=False,
                                     mean=cfg.mean, std=cfg.std, crop_mode=cfg.crop_mode, crop_pct=cfg.crop_pct)
        return TensorModelBundle(runtime.prepare_model(model.eval()), transform)


class SumsubLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        backbone = timm.create_model("convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", pretrained=False, num_classes=0)
        head = torch.nn.Sequential(torch.nn.Linear(1536, 128), torch.nn.ReLU(), torch.nn.Linear(128, 2))
        model = torch.nn.Sequential(OrderedDict([("model", backbone), ("clf", head)]))
        model.load_state_dict(torch.load(root / "midjourney200M.pt", map_location="cpu", weights_only=True))
        transform = transforms.Compose([transforms.Resize((640, 640)), transforms.ToTensor(),
                                        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)])
        return TensorModelBundle(runtime.prepare_model(model.eval()), transform)


class VitH5Loader(ModelLoader):
    """Load the Keras ViT H5 layout into the corresponding PyTorch modules."""

    def load(self, model_path, options, runtime):
        if h5py is None:
            raise RuntimeError("VitH5Loader requires h5py")

        root = Path(model_path)
        config = AutoConfig.from_pretrained(root, local_files_only=True)
        model = AutoModelForImageClassification.from_config(config)
        state = {}
        with h5py.File(root / "tf_model.h5", "r") as weights:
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
            for index in range(config.num_hidden_layers):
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
        model.load_state_dict(state)
        processor = AutoImageProcessor.from_pretrained(root, local_files_only=True)
        return HuggingFaceModelBundle(processor, runtime.prepare_model(model.eval()))


class VitHybridLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        processor = transformers.ViTHybridImageProcessor.from_pretrained(model_path, local_files_only=True)
        model = transformers.ViTHybridForImageClassification.from_pretrained(model_path, local_files_only=True)
        return HuggingFaceModelBundle(processor, runtime.prepare_model(model.eval()))


class MultiTaskClipVisionModel(torch.nn.Module):
    """Vision classifier defined in the syntheticbot model card."""

    def __init__(self, config, num_labels):
        super().__init__()
        self.vision_model = transformers.CLIPVisionModel(config)
        self.age_head = torch.nn.Linear(config.hidden_size, num_labels['age'])
        self.gender_head = torch.nn.Linear(config.hidden_size, num_labels['gender'])
        self.race_head = torch.nn.Linear(config.hidden_size, num_labels['race'])

    def forward(self, pixel_values):
        pooled = self.vision_model(pixel_values=pixel_values).pooler_output
        return {'age': self.age_head(pooled), 'gender': self.gender_head(pooled), 'race': self.race_head(pooled)}


class ClipAttributeLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        state = load_file(str(root / 'model.safetensors'))
        sizes = {name: state[f'{name}_head.weight'].shape[0] for name in ('age', 'gender', 'race')}
        model = MultiTaskClipVisionModel(transformers.CLIPVisionConfig.from_pretrained(root, local_files_only=True), sizes)
        model.load_state_dict(state)
        processor = transformers.CLIPImageProcessor.from_pretrained(root, local_files_only=True)
        return HuggingFaceModelBundle(processor, runtime.prepare_model(model.eval()))


@dataclass
class EnsembleBundle:
    model: torch.nn.Module
    processor: object
    transform: object


def snapshot_model(path, expected_hash):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_hash:
        raise ValueError(f"Unrecognized Bombek model implementation: {path}")
    native = ModuleType('bombek_snapshot')
    exec(compile(source, str(path), 'exec'), native.__dict__)
    return native


class BombekLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        root = Path(model_path)
        peft = import_module('peft')
        native = snapshot_model(root / 'model.py', options['model_source_sha256'])
        config = json.loads((root / 'config.json').read_text())
        vision = json.loads((root / 'siglip_config.json').read_text())['vision_config']
        lora = config['lora']

        class OfflineEnsemble(native.EnsembleAIDetector):
            # Keep the author's forward; the checkpoint already contains both backbones.
            def __init__(self):
                torch.nn.Module.__init__(self)
                siglip = transformers.SiglipVisionModel(transformers.SiglipVisionConfig.from_dict(vision)).to(torch.bfloat16)
                self.siglip = peft.get_peft_model(siglip, peft.LoraConfig(
                    r=lora['rank'], lora_alpha=lora['alpha'], lora_dropout=lora['dropout'],
                    target_modules=lora['siglip_target_modules']))
                self.dinov2 = timm.create_model(config['backbone_dinov2'], pretrained=False,
                                                num_classes=0, img_size=config['image_size'])
                for block in self.dinov2.blocks:
                    block.attn.qkv = native.LoRALinear(block.attn.qkv, lora['rank'], lora['alpha'], lora['dropout'])
                self.classifier = native.ClassificationHead(config['combined_dim'], config['classifier_hidden_dim'],
                                                            config['classifier_dropout'])

        model = OfflineEnsemble()
        scalar_types = [(np.core.multiarray.scalar, 'numpy._core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
        with torch.serialization.safe_globals(scalar_types):
            state = torch.load(root / 'pytorch_model.pt', map_location='cpu', weights_only=True)['model_state_dict']
        # Older Transformers checkpoints include an extra vision_model prefix.
        expected = set(model.state_dict())
        prefix = 'siglip.base_model.model.vision_model.'
        for key in list(state):
            if key not in expected and key.startswith(prefix):
                target = 'siglip.base_model.model.' + key[len(prefix):]
                if target in expected and target not in state:
                    state[target] = state.pop(key)
        model.load_state_dict(state)
        settings = json.loads((root / 'siglip_preprocessor_config.json').read_text())
        return EnsembleBundle(runtime.prepare_model(model.eval()), transformers.SiglipImageProcessor.from_dict(settings),
                              native.create_transforms(config['image_size']))
