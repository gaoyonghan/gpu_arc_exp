"""Opt-in, offline parameter comparison using actual locally supplied model weights."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compare(model_id, weights_root):
    import torch
    from transformers import AutoModelForObjectDetection, AutoModelForZeroShotObjectDetection, DetrForSegmentation
    from src.lineages.detection.components.loaders import (
        build_transformers_config, build_weighted_network, load_pretrained_local,
    )

    record = json.loads((ROOT / 'registry/detection' / model_id / 'model.json').read_text())
    path = weights_root / model_id
    factory = AutoModelForObjectDetection
    if record['lineage'] in {'prompt_conditioned_detection', 'shared_image_template_boxes'}:
        factory = AutoModelForZeroShotObjectDetection
    elif record['components']['loader'] == 'detr_encoder_decoder':
        from src.lineages.detection.components.detr_network import QueryDetector
        factory = QueryDetector
    elif record.get('options', {}).get('model_type') == 'detr_segmentation':
        factory = DetrForSegmentation
    config = build_transformers_config(record['network'])
    if hasattr(config, 'use_pretrained_backbone'):
        config.use_pretrained_backbone = False
    state = build_weighted_network(factory, config, path, record['weights']).state_dict()
    reference = load_pretrained_local(factory, path, config=config).state_dict()
    if state.keys() != reference.keys():
        raise ValueError(f'{model_id}: different state keys {state.keys() ^ reference.keys()}')
    for key, tensor in state.items():
        if tensor.dtype != reference[key].dtype or not torch.equal(tensor, reference[key]):
            raise ValueError(f'{model_id}: {key} differs')
    print(f'{model_id}: all {len(state)} entries equal', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights_root', type=Path)
    parser.add_argument('model_ids', nargs='+')
    args = parser.parse_args()
    for model_id in args.model_ids:
        compare(model_id, args.weights_root)
