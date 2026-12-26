"""Local network construction, checkpoint binding and graph loading."""
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from importlib import import_module

from ..contracts import bind


@dataclass
class ModelBundle:
    model: object
    assets: dict = field(default_factory=dict)


def prompt_detector(directory, config_dir, config=None):
    hf = import_module('transformers')
    cfg = hf.AutoConfig.from_pretrained(Path(directory) / config_dir, local_files_only=True, **(config or {}))
    return hf.AutoModelForZeroShotObjectDetection.from_config(cfg)


def tokenizer_asset(directory, config_dir):
    return import_module('transformers').AutoTokenizer.from_pretrained(Path(directory) / config_dir, local_files_only=True)


def verified_buffers(model, state, names):
    buffers, persistent = dict(model.named_buffers()), model.state_dict()
    for name in names:
        if name in state and name not in persistent:
            if name not in buffers or not state[name].equal(buffers[name]):
                raise ValueError(f'Checkpoint buffer differs from reconstructed buffer: {name}')
            del state[name]


def hf_detector(directory, config=None, config_dir=None, trust_remote_code=False, model_class="object_detection",
                attention=None):
    transformers = import_module("transformers")
    AutoConfig = transformers.AutoConfig
    AutoModelForObjectDetection = transformers.AutoModelForObjectDetection

    config_path = Path(directory) / config_dir if config_dir else Path(directory)
    cfg = AutoConfig.from_pretrained(
        config_path, local_files_only=True, trust_remote_code=trust_remote_code,
        **(config or {}),
    )
    classes = {"object_detection": AutoModelForObjectDetection}
    if model_class == "universal_segmentation":
        AutoModelForUniversalSegmentation = import_module("transformers").AutoModelForUniversalSegmentation
        classes[model_class] = AutoModelForUniversalSegmentation
    try:
        constructor = classes[model_class]
    except KeyError as error:
        raise ValueError(f"Unsupported Hugging Face model class: {model_class}") from error
    options = {} if attention is None else {'attn_implementation': attention}
    return constructor.from_config(cfg, **options)


def spatial_detector(directory, depth_config, use_predicted_intrinsics, iou_threshold):
    patch = import_module("unittest.mock").patch
    MDMModel = import_module("mdm.model.v2").MDMModel
    build_sam3_image_model = import_module("sam3.model_builder").build_sam3_image_model
    LingbotDepthBackend = import_module("wilddet3d.depth").LingbotDepthBackend
    EarlyDepthFusionLingbot = import_module("wilddet3d.depth.depth_fusion").EarlyDepthFusionLingbot
    wilddet3d_head = import_module("wilddet3d.head")
    Det3DCoder, RoI2Det3D = wilddet3d_head.Det3DCoder, wilddet3d_head.RoI2Det3D
    WildDet3D = import_module("wilddet3d.model").WildDet3D

    # The upstream constructor always downloads a second checkpoint. Supply the
    # embedded architecture instead; the complete state is strictly bound below.
    with patch.object(MDMModel, 'from_pretrained', lambda path: MDMModel(**depth_config)):
        geometry = LingbotDepthBackend(target_latent_dim=256, encoder_freeze_blocks=21)
    vision = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device='cpu',
                                    eval_mode=False, enable_segmentation=False)
    coder = Det3DCoder(ambiguous_rotation=False, canonical_rotation=False)
    head = RoI2Det3D(box_coder=coder, score_threshold=0., nms=True, iou_threshold=iou_threshold)
    return WildDet3D(sam3_model=vision, sam3_checkpoint=None, box_coder=coder,
                     geometry_backend=geometry, roi2det3d=head, backbone_freeze_blocks=28,
                     early_depth_fusion=EarlyDepthFusionLingbot(visual_dim=256, depth_dim=256, zero_init=True),
                     use_depth_input_test=False, use_predicted_intrinsics=use_predicted_intrinsics)


def yaml_detector(directory, config_file):
    DetectionModel = import_module("ultralytics.nn.tasks").DetectionModel

    spec = json.loads((directory / config_file).read_text(encoding='utf-8'))
    model = DetectionModel(spec['model'], verbose=False)
    model.names = {int(key): value for key, value in spec['names'].items()}
    if len(model.names) != model.model[-1].nc:
        raise ValueError('Label count does not match the detection head')
    return model


def yolox_detector(directory, experiment):
    spec = import_module(experiment).Exp()
    model = spec.get_model()
    model.names = spec.labels
    return model


def rf_detector(directory, config_file, segmentation_head=False):
    Namespace = import_module("argparse").Namespace
    build_model = import_module("rfdetr.models.lwdetr").build_model

    config = json.loads((directory / config_file).read_text(encoding='utf-8'))
    config.update(device='cpu', gradient_checkpointing=False, amp=False,
                  segmentation_head=segmentation_head)
    model = build_model(Namespace(**config))
    model.reinitialize_detection_head(config['num_classes'])
    return model


def read_safetensors(path):
    load_file = import_module("safetensors.torch").load_file
    return load_file(str(path))


def read_tensors(path, key=None, prefix='', numpy_scalar_metadata=False):
    torch = import_module("torch")
    allowed = []
    if numpy_scalar_metadata:
        np = import_module("numpy")
        scalar = import_module("numpy.core.multiarray").scalar
        allowed = [scalar, np.dtype, type(np.dtype('float64'))]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if key is not None:
        state = state[key]
    renamed = {name.removeprefix(prefix): value for name, value in state.items()}
    if len(renamed) != len(state):
        raise ValueError(f'Checkpoint prefix collision: {prefix}')
    return renamed


def _rename_keys(state, rename):
    converted = {rename(name): value for name, value in state.items()}
    if len(converted) != len(state):
        raise ValueError('Checkpoint key conversion produced duplicate names')
    state.clear()
    state.update(converted)


def strip_prefix(model, state, prefix):
    _rename_keys(state, lambda name: name.removeprefix(prefix))


def hf_key_renames(model, state):
    get_checkpoint_conversion_mapping = import_module(
        "transformers.conversion_mapping"
    ).get_checkpoint_conversion_mapping
    core_model_loading = import_module("transformers.core_model_loading")
    WeightRenaming, rename_source_key = core_model_loading.WeightRenaming, core_model_loading.rename_source_key

    rules = get_checkpoint_conversion_mapping(model.config.model_type)
    if not rules or not all(isinstance(rule, WeightRenaming) for rule in rules):
        raise ValueError('Expected a Transformers key-only checkpoint conversion')
    _rename_keys(state, lambda name: rename_source_key(name, rules, [])[0])


def frozen_bn_counters(model, state):
    expected = model.state_dict()
    for key in state.keys() - expected.keys():
        if key.endswith('.num_batches_tracked') and key.removesuffix('num_batches_tracked') + 'running_mean' in expected:
            del state[key]


def restore_tied(model, state):
    groups = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups[id(parameter)].append(name)
    for names in groups.values():
        if len(names) < 2:
            continue
        present = [state[name] for name in names if name in state]
        if present:
            if any(not value.equal(present[0]) for value in present[1:]):
                raise ValueError(f'Conflicting tied weights: {names}')
            for name in names:
                state.setdefault(name, present[0])


def strict_bind(model, state):
    model.load_state_dict(state, strict=True)


def hf_convert_and_bind(model, state):
    """Use the network's registered tensor conversions (e.g. fused QKV), rejecting partial loads."""
    get_model_conversion_mapping = import_module(
        "transformers.conversion_mapping"
    ).get_model_conversion_mapping
    convert_and_load_state_dict_in_model = import_module(
        "transformers.core_model_loading"
    ).convert_and_load_state_dict_in_model
    LoadStateDictConfig = import_module("transformers.modeling_utils").LoadStateDictConfig

    config = LoadStateDictConfig(weight_mapping=get_model_conversion_mapping(model, None, None),
                                 dtype=model.dtype)
    info, _ = convert_and_load_state_dict_in_model(model=model, state_dict=state, load_config=config,
                                                   tp_plan=model.tp_plan, disk_offload_index=None)
    if info.missing_keys or info.unexpected_keys or info.mismatched_keys or info.error_msgs or info.conversion_errors:
        raise ValueError(f'Checkpoint conversion failed: {info}')


def verified_module(path, sha256, module_key):
    torch = import_module("torch")
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != sha256:
            raise ValueError(f'Untrusted serialized checkpoint: {path}')
        stream.seek(0)
        module = torch.load(stream, weights_only=False, map_location='cpu')[module_key]
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f'{module_key} is not a torch module')
    return module.float()


def mobile_text_features(path, names, architecture, sha256, batch_size, device):
    mobileclip = import_module("mobileclip")
    torch = import_module("torch")

    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != sha256:
            raise ValueError(f'Unexpected text checkpoint: {path}')
    encoder = mobileclip.create_model_and_transforms(architecture, pretrained=str(path), device=device)[0].eval()
    tokenize = mobileclip.get_tokenizer(architecture)
    chunks = []
    for start in range(0, len(names), batch_size):
        tokens = tokenize(names[start:start + batch_size]).to(device)
        features = encoder.encode_text(tokens).float()
        chunks.append(features / features.norm(dim=-1, keepdim=True))
    return torch.cat(chunks)


def install_vocabulary(model, directory, runtime, labels_file, encoder, projection, proposal_threshold, max_det):
    torch = import_module("torch")

    names = [line.strip() for line in (directory / labels_file).read_text(encoding='utf-8').splitlines() if line.strip()]
    with torch.no_grad():
        embeddings = mobile_text_features(directory / encoder['file'], names, device=runtime.device, **encoder['kwargs'])
        projector = verified_module(directory / projection['file'], **projection['kwargs']).eval().to(runtime.device)
        projector.set_classes(names, projector.model[-1].get_tpe(embeddings[None]))
        projector.fuse(verbose=False)
        vocabulary = torch.nn.ModuleList(branch[-1] for branch in projector.model[-1].cv3)
        model.set_vocab(vocabulary, names)
        head = model.model[-1]
        head.is_fused = True
        head.conf = proposal_threshold
        head.max_det = max_det
        model.fuse(verbose=False)


def region_language_model(directory, dtype, attention):
    torch = import_module("torch")
    AutoTokenizer = import_module("transformers").AutoTokenizer
    OmChatQwen25VLForCausalLM = import_module("vlm_fo1.model").OmChatQwen25VLForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=False, local_files_only=True)
    model, report = OmChatQwen25VLForCausalLM.from_pretrained(
        directory, torch_dtype=getattr(torch, dtype), attn_implementation=attention,
        use_safetensors=True, local_files_only=True, low_cpu_mem_usage=True, output_loading_info=True,
    )
    if any(report.values()):
        raise ValueError(f'Checkpoint mismatch: {report}')
    processors = (model.get_vision_tower().image_processor, model.get_vision_tower_aux().image_processor)
    return ModelBundle(model, {'tokenizer': tokenizer, 'processors': processors})


def build_loader(network, checkpoint):
    kind = network['type']
    if kind == 'region_language_model':
        if checkpoint != {'type': 'sharded_safetensors'}:
            raise ValueError('Expected local sharded safetensors')
        initialize = bind({kind: region_language_model}, network, None)
    elif network == {'type': 'serialized_module'}:
        if set(checkpoint) - {'file', 'reader', 'initialize'}:
            raise ValueError('Unexpected serialized module checkpoint fields')
        restore = bind({'verified_module': verified_module}, checkpoint['reader'], None)
        configure = [bind({'install_vocabulary': install_vocabulary}, step, None, None, None)
                     for step in checkpoint.get('initialize', [])]

        def load_module(directory, runtime):
            directory = Path(directory)
            model = restore(directory / checkpoint['file']).eval()
            if configure:
                # Initialize device-dependent assets before optional parallel wrapping.
                model = model.to(runtime.device)
                for step in configure:
                    step(model, directory, runtime)
            return ModelBundle(runtime.prepare_model(model).eval())

        return load_module
    elif network == {'type': 'onnx_graph'}:
        if set(checkpoint) - {'file', 'labels_file', 'anchors_file'} or 'file' not in checkpoint:
            raise ValueError('ONNX requires a graph file and optional labels_file')

        def load_graph(directory, runtime):
            directory = Path(directory)
            session = runtime.load_session(str(directory / checkpoint['file']))
            assets = {}
            if 'anchors_file' in checkpoint:
                np = import_module("numpy")
                assets['anchors'] = np.loadtxt(directory / checkpoint['anchors_file'], delimiter=',', dtype=np.float32)
            if 'labels_file' in checkpoint:
                path = directory / checkpoint['labels_file']
                text = path.read_text(encoding='utf-8')
                if path.suffix == '.json':
                    assets['labels'] = {int(k): v for k, v in json.loads(text)['id2label'].items()}
                else:
                    assets['labels'] = text.splitlines()
            return ModelBundle(session, assets)

        return load_graph
    else:
        construct = bind({'hf_detector': hf_detector, 'prompt_detector': prompt_detector, 'spatial_detector': spatial_detector,
                          'yaml_detector': yaml_detector, 'yolox_detector': yolox_detector,
                          'rf_detector': rf_detector}, network, None)
        read = bind({'safetensors': read_safetensors, 'torch': read_tensors}, checkpoint['reader'], None)
        apply_weights = bind({'strict_bind': strict_bind, 'hf_convert_and_bind': hf_convert_and_bind},
                             checkpoint.get('bind', {'type': 'strict_bind'}), None, None)
        transforms = [bind({'frozen_bn_counters': frozen_bn_counters, 'restore_tied': restore_tied,
                            'verified_buffers': verified_buffers, 'strip_prefix': strip_prefix, 'hf_key_renames': hf_key_renames},
                           step, None, None) for step in checkpoint.get('transforms', [])]

        def initialize(directory):
            model = construct(directory)
            state = read(directory / checkpoint['file'])
            for transform in transforms:
                transform(model, state)
            apply_weights(model, state)
            assets = {}
            if kind == 'prompt_detector':
                assets['tokenizer'] = tokenizer_asset(directory, network['kwargs']['config_dir'])
            return ModelBundle(model, assets)

    def load(directory, runtime):
        bundle = initialize(Path(directory))
        bundle.model = runtime.prepare_model(bundle.model).eval()
        return bundle

    return load
