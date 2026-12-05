from pathlib import Path
import sys
from unittest.mock import patch


def load_prompt_free(weight_path, source_dir, device, options):
    root = Path(source_dir).resolve()
    sys.path.insert(0, str(root))
    import mobileclip
    import torch
    from ultralytics import YOLOE
    from ultralytics.nn.modules.head import YOLOEDetect
    from .ultra_rect import UltraRectBoxes

    weights = Path(weight_path)
    vocab_names = [row.strip() for row in (root / 'tools/ram_tag_list.txt').read_text().splitlines() if row.strip()]
    original_create = mobileclip.create_model_and_transforms
    def create_local(*args, **kwargs):
        if kwargs.get('pretrained') == 'mobileclip_blt.pt':
            kwargs['pretrained'] = str(weights.with_name('mobileclip_blt.pt'))
        return original_create(*args, **kwargs)
    with patch.object(mobileclip, 'create_model_and_transforms', create_local), torch.no_grad():
        unfused = YOLOE(str(weights.with_name('yoloe-11s-seg.pt'))).eval().to(device)
        vocab = unfused.get_vocab(vocab_names)
        model = YOLOE(str(weights)).to(device)
        model.set_vocab(vocab, names=vocab_names)
        head = model.model.model[-1]
        head.is_fused = True
        head.max_det = options["max_det"]
        head.__class__ = YOLOEDetect
        model.model.fuse()
    class PromptFreeBoxes(UltraRectBoxes):
        def order_inputs(self, records, inputs):
            return records

        def batch_shape(self, images):
            return [self.size, self.size]

        def predict_batch(self, images, threshold):
            head.conf = threshold
            return super().predict_batch(images, threshold)

    predictor = PromptFreeBoxes(model.model, torch.device(device), options, 'yoloe')
    predictor.decoder.is_lvis = False  # Frame output uses zero-based vocabulary indices.
    return predictor
