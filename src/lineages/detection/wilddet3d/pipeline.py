"""WildDet3D native RGB/text prediction with the pinned MX configuration."""
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


@contextmanager
def cached_prompt_features(predictor, text_features):
    """Reuse the native image/geometry features for prompt groups of one image."""
    model = predictor.wilddet3d
    backbone = model.sam3.backbone
    native_text = backbone.forward_text

    def encode_text(texts, device):
        key = tuple(texts)
        if key not in text_features:
            text_features[key] = native_text(texts, device=device)
        return text_features[key]

    def once(function):
        result = None

        def encode(*args, **kwargs):
            nonlocal result
            if result is None:
                result = function(*args, **kwargs)
            return result

        return encode

    with ExitStack() as patches:
        patches.enter_context(patch.object(backbone, 'forward_text', encode_text))
        patches.enter_context(patch.object(backbone, 'forward_image', once(backbone.forward_image)))
        geometry = model.geometry_backend
        if geometry is not None:
            patches.enter_context(patch.object(geometry, 'forward', once(geometry.forward)))
        yield


class WildDet3DBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        request = record['request']
        source = Path(request['source_dir']).resolve()
        for path in (source, source / 'third_party/sam3', source / 'third_party/lingbot_depth'):
            sys.path.insert(0, str(path))
        from configs.base.model import get_wilddet3d_cfg, get_wilddet3d_hyperparams_cfg
        from mdm.model.v2 import MDMModel
        from vis4d.config import class_config, instantiate_classes
        from wilddet3d.inference import WildDet3DPredictor
        from wilddet3d.preprocessing import preprocess

        categories = request['categories']
        if not categories or not all(isinstance(name, str) and name.strip() for name in categories):
            raise ValueError('request.categories requires ordered text prompts')
        geometry = json.loads(Path(request['geometry_config']).read_text())['model_config']
        def local_geometry(model_cls, path, **kwargs):
            if str(path) != 'pretrained/lingbot-depth/postrain-dc-vitl14/model.pt':
                raise ValueError(f'Unexpected geometry checkpoint: {path}')
            return model_cls(**geometry)

        params = get_wilddet3d_hyperparams_cfg(num_epochs=12, samples_per_gpu=4, workers_per_gpu=4, base_lr=1e-4)
        config, _ = get_wilddet3d_cfg(params=params, sam3_checkpoint=None, geometry_backend_type='lingbot_depth',
                                      lingbot_encoder_freeze_blocks=21, backbone_freeze_blocks=28, canonical_rotation=True)
        config.init_args.sam3_checkpoint = None
        config.init_args.sam3_model = class_config('sam3.model_builder.build_sam3_image_model',
            checkpoint_path=None, load_from_HF=False, device='cpu', eval_mode=False,
            enable_segmentation=False, compile=False)
        with patch.object(MDMModel, 'from_pretrained', classmethod(local_geometry)):
            model = instantiate_classes(config)
        saved = torch.load(model_path, map_location='cpu', mmap=True, weights_only=True)
        state = saved.get('state_dict', saved)
        model.load_state_dict({k.removeprefix('model.'): v for k, v in state.items()}, strict=True)
        instance = cls()
        instance.model = WildDet3DPredictor(model, score_threshold=0, score_3d_threshold=0).to(backend.device).eval()
        instance.device = backend.device
        instance.categories = categories
        instance.cache_features = request.get('cache_prompt_features', False)
        instance.text_features = {}
        instance.prompt_batch_size = request.get('prompt_batch_size', len(categories))
        if not isinstance(instance.prompt_batch_size, int) or instance.prompt_batch_size < 1:
            raise ValueError('request.prompt_batch_size must be a positive integer')
        if instance.prompt_batch_size < len(categories) and model.roi2det3d.class_agnostic_nms:
            raise ValueError('Prompt batching requires class-specific NMS')
        instance.camera = None if 'intrinsics' not in request else np.asarray(request['intrinsics'], dtype=np.float32).reshape(3, 3)
        instance.preprocess = preprocess
        return instance

    def predict_batch(self, images, threshold):
        results = []
        for image in images:
            data = self.preprocess(np.asarray(image, dtype=np.float32), self.camera)
            inputs = dict(images=data['images'].to(self.device),
                          intrinsics=data['intrinsics'].to(self.device)[None],
                          input_hw=[data['input_hw']], original_hw=[data['original_hw']],
                          padding=[data['padding']], return_predicted_intrinsics=True)
            detections = []
            with ExitStack() as features:
                if self.cache_features:
                    features.enter_context(cached_prompt_features(self.model, self.text_features))
                for start in range(0, len(self.categories), self.prompt_batch_size):
                    prompts = self.categories[start:start + self.prompt_batch_size]
                    boxes, _, _, scores, _, labels, *_ = self.model(**inputs, input_texts=prompts)
                    for box, score, label in zip(boxes[0].tolist(), scores[0].tolist(), labels[0].tolist(), strict=True):
                        if score >= threshold:
                            detections.append({'bbox_xyxy': box, 'score': score, 'class_id': start + label})
            results.append(detections)
        return results
