"""WildDet3D native RGB/text prediction with the pinned MX configuration."""
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ..components import loaders
from ..components.registry import bind_operation, bind_slots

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


def prepare_camera_image(image, camera, canvas, operations):
    """Prepare RGB pixels and the matching intrinsics for the native camera model."""
    original = (image.height, image.width)
    resized = operations['size'](original, canvas=canvas)
    pixels = operations['resize'](operations['tensor'](image), resized)
    pixels = operations['normalize'](pixels)
    pixels, (left, top, right, bottom) = operations['pad'](pixels, canvas)
    # The publisher supplies (height ratio, width ratio) to its x/y intrinsic scaler.
    gains = np.asarray(resized, dtype=np.float64) / original
    intrinsics = operations['camera'](original, camera).copy()
    intrinsics[:2] *= gains.astype(np.float32)[:, None]
    intrinsics = operations['affine'](intrinsics, offset_xy=(left, top))
    return dict(images=pixels.contiguous()[None], intrinsics=torch.from_numpy(intrinsics),
                input_hw=canvas, original_hw=original, padding=[left, right, top, bottom])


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

        categories = request['categories']
        if not categories or not all(isinstance(name, str) and name.strip() for name in categories):
            raise ValueError('request.categories requires ordered text prompts')
        geometry = record['geometry_network']
        def local_geometry(model_cls, path, **kwargs):
            if str(path) != 'pretrained/lingbot-depth/postrain-dc-vitl14/model.pt':
                raise ValueError(f'Unexpected geometry checkpoint: {path}')
            return model_cls(**geometry)

        params = get_wilddet3d_hyperparams_cfg(num_epochs=12, samples_per_gpu=4, workers_per_gpu=4, base_lr=1e-4)
        config, _ = get_wilddet3d_cfg(params=params, sam3_checkpoint=None, **record['network'])
        config.init_args.sam3_checkpoint = None
        config.init_args.sam3_model = class_config('sam3.model_builder.build_sam3_image_model',
            checkpoint_path=None, load_from_HF=False, device='cpu', eval_mode=False,
            enable_segmentation=False, compile=False)
        with patch.object(MDMModel, 'from_pretrained', classmethod(local_geometry)):
            model = instantiate_classes(config)
        weights = record['weights']
        saved = loaders.read_checkpoint(model_path, mmap=weights['mmap'])
        state = loaders.extract_state_dict(saved, weights['key'], fallback_to_root=True)
        loaders.bind_state_dict(model, loaders.strip_state_prefix(state, weights['prefix']))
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
        instance.canvas = tuple(record['preprocess']['canvas'])
        instance.pre = bind_slots('preprocess', record['preprocess']['operations'], {
            'size': (1, ('canvas',)), 'tensor': (1, ()), 'resize': (2, ()), 'normalize': (1, ()),
            'pad': (2, ()), 'camera': (2, ()), 'affine': (1, ('offset_xy',)),
        })
        instance.forward = bind_operation('forward', record['forward'], inputs=('model',))
        instance.post = bind_slots('postprocess', record['postprocess']['operations'], {
            'filter': (2, ()), 'format': (3, ()),
        })
        return instance

    def predict_batch(self, images, threshold):
        results = []
        for image in images:
            data = prepare_camera_image(image, self.camera, self.canvas, self.pre)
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
                    boxes, _, _, scores, _, labels, *_ = self.forward(self.model, **inputs, input_texts=prompts)
                    keep = self.post['filter'](scores[0], threshold)
                    detections.extend(self.post['format'](boxes[0][keep].tolist(), scores[0][keep].tolist(),
                                                          (labels[0][keep] + start).tolist()))
            results.append(detections)
        return results
