from ..contracts import CheckpointReader, EncoderLoader, Fusion, HeadLoader, Postprocessor, PreprocessorFactory
from .encoders import load_siglip_pooled, load_timm_qkv_lora
from .fusions import concatenate
from .heads import load_binary_mlp
from .loaders import read_prefixed_state_dict
from .postprocessors import binary_probability
from .preprocessors import imagenet_square, siglip_pixels


CHECKPOINT_READERS: dict[str, CheckpointReader] = {'prefixed_model_state_dict': read_prefixed_state_dict}
ENCODERS: dict[str, EncoderLoader] = {'siglip_lora_pooled': load_siglip_pooled, 'timm_qkv_lora': load_timm_qkv_lora}
PREPROCESSORS: dict[str, PreprocessorFactory] = {'siglip_pixels': siglip_pixels, 'imagenet_square': imagenet_square}
FUSIONS: dict[str, Fusion] = {'concatenate': concatenate}
HEADS: dict[str, HeadLoader] = {'binary_mlp': load_binary_mlp}
POSTPROCESSORS: dict[str, Postprocessor] = {'binary_probability': binary_probability}
