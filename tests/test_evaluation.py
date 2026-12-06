import json

import numpy as np
import pytest
from PIL import Image

from src.evaluation.segmentation.benchmarks.cityscapes import write_ground_truth
from src.evaluation.segmentation.evaluator import evaluate


def save_mask(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.array([values], dtype=np.uint8)).save(path)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_cityscapes_matches_independent_manifests_and_ignores_void(tmp_path):
    gt_root = tmp_path / "gtFine" / "val"
    first = "city_000000_000000"
    second = "city_000000_000001"
    save_mask(gt_root / "city" / f"{first}_gtFine_labelIds.png", [7, 7, 0])
    save_mask(gt_root / "city" / f"{second}_gtFine_labelIds.png", [26, 26, 26])

    gt = tmp_path / "labels" / "ground_truth.jsonl"
    assert write_ground_truth(gt_root, gt) == 2

    run_dir = tmp_path / "run"
    save_mask(run_dir / "a.png", [0, 0, 255])
    save_mask(run_dir / "b.png", [13, 13, 0])
    predictions = run_dir / "predictions.jsonl"
    write_jsonl(
        predictions,
        [
            {
                "sample_id": f"city/{second}_leftImg8bit",
                "predictions": {"mask": "b.png"},
            },
            {
                "sample_id": f"city/{first}_leftImg8bit",
                "predictions": {"mask": "a.png"},
            },
        ],
    )

    result = evaluate(
        {"benchmark": "cityscapes", "predictions": predictions, "ground_truth": gt}
    )
    assert result["coverage"]["scored_samples"] == 2
    assert result["metrics"]["mIoU"] == pytest.approx(2 / 3)
    assert result["metrics"]["AP50"] == pytest.approx(1.0)
    assert result["metrics"]["AP75"] == pytest.approx(0.5)
    assert result["metrics"]["Mask AP@[.50:.95]"] == pytest.approx(0.7)


def test_foreground_iou_uses_foreground_only(tmp_path):
    save_mask(tmp_path / "target.png", [1, 1, 0, 0])
    save_mask(tmp_path / "prediction.png", [1, 0, 1, 0])
    gt = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(gt, [{"sample_id": "a", "target": {"mask": "target.png"}}])
    write_jsonl(
        predictions, [{"sample_id": "a", "predictions": {"mask": "prediction.png"}}]
    )
    result = evaluate(
        {"benchmark": "binary", "predictions": predictions, "ground_truth": gt}
    )
    assert result["metrics"] == pytest.approx(
        {"IoU": 1 / 3, "Mask AP@[.50:.95]": 0, "AP50": 0, "AP75": 0}
    )


def test_evaluation_checks_coverage_before_reading_masks(tmp_path):
    gt = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(gt, [{"sample_id": "expected", "target": {"mask": "target.png"}}])
    write_jsonl(
        predictions, [{"sample_id": "other", "predictions": {"mask": "other.png"}}]
    )
    with pytest.raises(ValueError, match="coverage"):
        evaluate(
            {"benchmark": "binary", "predictions": predictions, "ground_truth": gt}
        )


def test_cityscapes_reads_integer_ids_from_one_bit_png(tmp_path):
    save_mask(tmp_path / "mask.png", [0, 0])
    with Image.new("1", (2, 1), 1) as image:
        image.save(tmp_path / "target.png")
    gt = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(gt, [{"sample_id": "a", "target": {"mask": "target.png"}}])
    write_jsonl(predictions, [{"sample_id": "a", "predictions": {"mask": "mask.png"}}])
    result = evaluate(
        {"benchmark": "cityscapes", "predictions": predictions, "ground_truth": gt}
    )
    assert result["metrics"]["mIoU"] is None
    assert result["metrics"]["AP50"] is None


def test_evaluation_entry_refreshes_a_completed_metrics_file(tmp_path, monkeypatch):
    import sys

    from evaluate import main

    save_mask(tmp_path / "mask.png", [0, 1])
    gt = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(gt, [{"sample_id": "a", "target": {"mask": "mask.png"}}])
    write_jsonl(predictions, [{"sample_id": "a", "predictions": {"mask": "mask.png"}}])
    output = tmp_path / "results.json"
    output.write_text('{"benchmark": "old"}', encoding="utf-8")
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "task": "segmentation",
                "benchmark": "binary",
                "predictions": str(predictions),
                "ground_truth": str(gt),
                "metrics": ["IoU"],
                "output": str(output),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--config", str(config)])
    main()

    assert json.loads(output.read_text(encoding="utf-8"))["metrics"] == {"IoU": 1.0}


def test_evaluation_entry_preserves_manifests_when_output_path_conflicts(
    tmp_path, monkeypatch
):
    import sys

    from evaluate import main

    save_mask(tmp_path / "target.png", [0, 1])
    save_mask(tmp_path / "prediction.png", [0, 1])
    gt = tmp_path / "ground_truth.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(gt, [{"sample_id": "a", "target": {"mask": "target.png"}}])
    write_jsonl(
        predictions, [{"sample_id": "a", "predictions": {"mask": "prediction.png"}}]
    )
    config = tmp_path / "evaluation.json"
    config.write_text(
        json.dumps(
            {
                "task": "segmentation",
                "benchmark": "binary",
                "predictions": str(predictions),
                "ground_truth": str(gt),
                "output": str(predictions),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--config", str(config)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert json.loads(predictions.read_text(encoding="utf-8"))["sample_id"] == "a"
