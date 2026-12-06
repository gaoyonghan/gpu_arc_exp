import json
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.config import PROJECT_DIR, load_json, project_path
from src.lineages.segmentation.semantic_segmentation.components.postprocessors import (
    SemanticMaskPostprocessor,
)
from src.pipeline import segmentation
from src.registry import build_lineage, load_model_record
from src.runtime import create_backend


def test_registered_segformer_loads_its_configuration_and_pytorch_weights():
    config = load_json(PROJECT_DIR / "configs/inference.json")
    record = load_model_record(config["model_id"], PROJECT_DIR)
    assert record["options"]["use_safetensors"] is False
    runtime = create_backend({"backend": "torch", "device": "cpu"})

    lineage = build_lineage(record, project_path(config["model_path"]), runtime)
    bundle = lineage.model_bundle

    assert bundle.model.config.id2label[0] == "road"
    assert bundle.processor.size == {"height": 512, "width": 512}


def test_postprocessor_resizes_each_image_before_selecting_classes():
    logits = torch.tensor([[[[4.0, 0.0]], [[0.0, 3.0]]]]).repeat(2, 1, 1, 1)
    masks = SemanticMaskPostprocessor().postprocess(logits, [(1, 3), (2, 4)])
    assert masks[0].tolist() == [[0, 0, 1]]
    assert masks[1].tolist() == [[0, 0, 1, 1], [0, 0, 1, 1]]


def test_inference_records_match_nested_images(monkeypatch, tmp_path):
    class Backend:
        def inference_context(self):
            return nullcontext()

    class Lineage:
        def predict_batch(self, images):
            logits = torch.ones(len(images), 1, 1, 1)
            sizes = [(image.height, image.width) for image in images]
            return SemanticMaskPostprocessor().postprocess(logits, sizes)

    monkeypatch.setattr(segmentation, "create_backend", lambda _: Backend())
    monkeypatch.setattr(segmentation, "build_lineage", lambda *_: Lineage())
    image_root = tmp_path / "images"
    (image_root / "city").mkdir(parents=True)
    Image.new("RGB", (7, 3)).save(image_root / "city" / "a.jpg")
    Image.new("RGB", (4, 5)).save(image_root / "city" / "b.png")
    output = tmp_path / "predictions" / "predictions.jsonl"
    ground_truth = output.with_name("ground_truth.jsonl")
    output.parent.mkdir()
    ground_truth.write_text('{"sample_id":"city/a","target":{"mask":"label.png"}}\n')
    config = {
        "model_id": "model",
        "model_path": "local",
        "input": {"image_dir": image_root, "recursive": True},
        "runtime": {"batch_size": 2},
    }
    assert segmentation.run(config, {}, output) == 2
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["sample_id"] for row in rows] == ["city/a", "city/b"]
    for row, size in zip(rows, [(7, 3), (4, 5)]):
        mask_path = Path(row["predictions"]["mask"])
        assert not mask_path.is_absolute()
        with Image.open(output.parent / mask_path) as mask:
            assert mask.size == size
            assert mask.getextrema() == (0, 0)
    with pytest.raises(FileExistsError):
        segmentation.run(config, {}, output)
    assert ground_truth.read_text() == (
        '{"sample_id":"city/a","target":{"mask":"label.png"}}\n'
    )
