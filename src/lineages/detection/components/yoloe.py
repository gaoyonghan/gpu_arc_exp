from pathlib import Path
import sys
from unittest.mock import patch

from .loaders import install_vocabulary, verify_artifact


def generate_vocabulary(model, names, mobileclip_path):
    import mobileclip

    create = mobileclip.create_model_and_transforms

    def create_local(*args, **kwargs):
        if kwargs.get('pretrained') == 'mobileclip_blt.pt':
            kwargs['pretrained'] = str(mobileclip_path)
        return create(*args, **kwargs)

    with patch.object(mobileclip, 'create_model_and_transforms', create_local):
        return model.get_vocab(names)


def fuse_detection_head(model, max_det):
    from ultralytics.nn.modules.head import YOLOEDetect

    head = model.model.model[-1]
    head.is_fused = True
    head.max_det = max_det
    head.__class__ = YOLOEDetect
    model.model.fuse()
    return model.model, head


def load_prompt_free(weight_path, source_dir, device, manifest):
    root = Path(source_dir).resolve()
    weights = Path(weight_path)
    paths = [weights, weights.with_name('yoloe-11s-seg.pt'), weights.with_name('mobileclip_blt.pt')]
    prompt_free, unfused_path, mobileclip_path = (
        verify_artifact(path, manifest['sha256'][path.name]) for path in paths
    )
    sys.path.insert(0, str(root))
    import torch
    from ultralytics import YOLOE

    names = [line.strip() for line in (root / 'tools/ram_tag_list.txt').read_text().splitlines() if line.strip()]
    with torch.no_grad():
        unfused = YOLOE(str(unfused_path)).eval().to(device)
        vocabulary = generate_vocabulary(unfused, names, mobileclip_path)
        model = YOLOE(str(prompt_free)).to(device)
        install_vocabulary(model, vocabulary, names)
        return fuse_detection_head(model, manifest['max_det'])
