# Local checkpoint binding evidence

Scope: 27 registered detectors formerly using `build_weighted_network` (11 strict, 16 publisher). On CPU, we constructed each network from its registry record, bound the named local checkpoint using the registered recipe, and compared its entire `state_dict()` with the same factory loaded with `from_pretrained(local_files_only=True, config=config)`. All 16,563 named entries across these models, including persistent buffers, were exactly equal by `torch.equal`; no extra or missing keys. This verifies loading, not predictions, AP or GPU performance.

| Model | Transformers | File | Bound entries | Same-object aliases absent from file |
|---|---|---|---:|---:|
| `Aryn/deformable-detr-DocLayNet` | 4.50.0 | `model.safetensors` | 654 | 56 |
| `IDEA-Research/grounding-dino-base` | 4.50.0 | `model.safetensors` | 1272 | 66 |
| `IDEA-Research/grounding-dino-tiny` | 4.50.0 | `model.safetensors` | 1056 | 66 |
| `PaddlePaddle/PP-DocLayoutV3_safetensors` | 5.8.1 | `model.safetensors` | 915 | 8 |
| `PekingU/rtdetr_r101vd_coco_o365` | 4.50.0 | `model.safetensors` | 1067 | 48 |
| `PekingU/rtdetr_r50vd` | 4.50.0 | `model.safetensors` | 812 | 48 |
| `PekingU/rtdetr_v2_r50vd` | 4.50.0 | `model.safetensors` | 818 | 48 |
| `SenseTime/deformable-detr` | 4.50.0 | `model.safetensors` | 585 | 40 |
| `TahaDouaji/detr-doc-table-detection` | 4.50.0 | `model.safetensors` | 530 | 0 |
| `cmarkea/detr-layout-detection` | 4.50.0 | `model.safetensors` | 562 | 0 |
| `facebook/detr-resnet-101` | 4.50.0 | `model.safetensors` | 785 | 0 |
| `facebook/detr-resnet-101-dc5` | 4.50.0 | `model.safetensors` | 785 | 0 |
| `facebook/detr-resnet-50` | 4.50.0 | `model.safetensors` | 530 | 0 |
| `google/owlv2-base-patch16` | 4.50.0 | `model.safetensors` | 418 | 0 |
| `google/owlv2-base-patch16-ensemble` | 4.50.0 | `model.safetensors` | 418 | 0 |
| `google/owlv2-large-patch14-ensemble` | 4.50.0 | `model.safetensors` | 610 | 0 |
| `google/owlvit-base-patch32` | 4.50.0 | `model.safetensors` | 412 | 0 |
| `google/owlvit-large-patch14` | 4.50.0 | `pytorch_model.bin` | 604 | 0 |
| `hustvl/yolos-base` | 4.50.0 | `pytorch_model.bin` | 212 | 0 |
| `hustvl/yolos-small` | 4.50.0 | `model.safetensors` | 212 | 0 |
| `hustvl/yolos-tiny` | 4.50.0 | `model.safetensors` | 211 | 0 |
| `jozhang97/deta-swin-large` | 4.50.0 | `model.safetensors` | 848 | 56 |
| `microsoft/table-transformer-detection` | 4.50.0 | `model.safetensors` | 367 | 0 |
| `nickmuchi/yolos-small-finetuned-license-plate-detection` | 4.50.0 | `pytorch_model.bin` | 212 | 0 |
| `omlab/omdet-turbo-swin-tiny-hf` | 4.50.0 | `model.safetensors` | 868 | 0 |
| `valentinafevu/yolos-fashionpedia` | 4.50.0 | `pytorch_model.bin` | 212 | 0 |
| `yainage90/fashion-object-detection` | 4.50.0 | `model.safetensors` | 588 | 0 |

Grounding DINO, RT-DETR, DETA and Deformable DETR store some tied parameters once. The transform consults the instantiated model’s parameter identities, never shape alone. OWLViT exports two additional position-ID buffers; the transform verifies exact equality with the locally reconstructed buffers. The frozen batch-normalization modules in DETR, Table Transformer and Deformable DETR handle their obsolete update counters through their own strict load hooks.

PP-DocLayoutV3 in Transformers 5.8.1 needs 52 old names mapped to current encoder/decoder names, 8 tied parameters restored and 49 batch-norm counters initialized by the native BatchNorm checkpoint migration hook. The declared rename rules only apply if the original key is absent in the constructed model. The resulting 915 entries are equal to those from the local publisher loader. No missing trainable parameters are filled with initialization values.

Replay: from the repository root run `python tests/verify_detection_weights.py /path/to/weights <model-id> [...]` in the matching environment. The weight root is organized as `owner/model/`. Use `HF_HUB_OFFLINE=1` for an offline comparison.
