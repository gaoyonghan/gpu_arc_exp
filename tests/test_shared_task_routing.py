import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.evaluation.detection.evaluator import evaluate as evaluate_detection
from src.evaluation.registry import EVALUATORS
from src.registry import LINEAGES, load_model_record
from src.runtime import BACKENDS, create_backend


ROOT = Path(__file__).resolve().parents[1]


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_without_duplicate_keys(path):
    return json.loads(path.read_text(), object_pairs_hook=_reject_duplicate_keys)


def test_registry_combines_classification_and_detection_records():
    records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
    tasks = [record["task"] for record in records.values()]
    assert len(records) == 187
    assert tasks.count("classification") == 126
    assert tasks.count("detection") == 61


def test_model_records_keep_task_specific_recipe_shape():
    classification = load_model_record("Ahmed9275/Vit-Cifar100", ROOT)
    detection = load_model_record("facebook/detr-resnet-50", ROOT)

    assert classification["task"] == "classification"
    assert classification["components"]["network"]
    assert detection["task"] == "detection"
    assert detection["lineage"] == "query_box_detection"
    assert detection["components"]["loader"] == "detr_encoder_decoder"
    assert detection["preprocess"]


def test_shared_entrypoints_register_both_tasks():
    from run_inference import PIPELINES

    assert set(PIPELINES) == {"classification", "detection"}
    assert EVALUATORS["detection"] is evaluate_detection
    assert set(LINEAGES) >= {
        "direct_score_classification",
        "multiscale_detection",
        "query_box_detection",
        "prompt_conditioned_detection",
        "shared_image_template_boxes",
        "geometry_detection",
    }


def test_runtime_registry_has_lazy_onnx_backend():
    assert set(BACKENDS) == {"torch", "onnxruntime"}
    backend = create_backend({"backend": "onnxruntime", "device": "cpu"})
    assert backend.device_type == "cpu"
    assert callable(backend.open_session)


def test_every_detection_record_resolves_to_a_matching_recipe():
    records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
    detection = {model_id: record for model_id, record in records.items()
                 if record["task"] == "detection"}

    assert len(detection) == 61
    for model_id, record in detection.items():
        assert record["lineage"] in LINEAGES, model_id
        recipe_path = ROOT / "registry" / record["recipe"]
        assert recipe_path.is_file(), (model_id, recipe_path)
        recipe = json.loads(recipe_path.read_text())
        assert recipe["lineage"] == record["lineage"], model_id


def test_onnx_cpu_backend_requires_cpu_provider():
    from src.runtime.onnx_backend import OnnxBackend

    opened = []
    with patch("src.lineages.detection.components.loaders.open_onnx_session",
               side_effect=lambda path, providers, **kwargs: opened.append((path, providers, kwargs)) or "session"):
        assert OnnxBackend({"device": "cpu"}).open_session("graph.onnx") == "session"

    assert opened == [("graph.onnx", ["CPUExecutionProvider"],
                       {"required_provider": "CPUExecutionProvider"})]


def test_onnx_gpu_backend_errors_when_no_gpu_provider_is_available():
    from src.runtime.onnx_backend import OnnxBackend

    fake_ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    with patch.dict("sys.modules", {"onnxruntime": fake_ort}):
        try:
            OnnxBackend({"device": "cuda:0"}).open_session("graph.onnx")
        except RuntimeError as error:
            assert "no MACA or CUDA provider" in str(error)
        else:
            raise AssertionError("GPU request should fail without a GPU execution provider")


def test_onnx_gpu_backend_prefers_maca_provider_when_available():
    from src.runtime.onnx_backend import OnnxBackend

    fake_ort = SimpleNamespace(get_available_providers=lambda: [
        "CPUExecutionProvider", "MACAExecutionProvider", "CUDAExecutionProvider"
    ])
    opened = []
    with patch.dict("sys.modules", {"onnxruntime": fake_ort}), \
         patch("src.lineages.detection.components.loaders.open_onnx_session",
               side_effect=lambda path, providers, **kwargs: opened.append((path, providers, kwargs)) or "session"):
        assert OnnxBackend({"device": "cuda:2"}).open_session("graph.onnx") == "session"

    assert opened == [("graph.onnx", [("MACAExecutionProvider", {"device_id": 2})],
                       {"required_provider": "MACAExecutionProvider"})]
