from importlib import import_module
from pathlib import Path

from src.config import load_json


LINEAGES = {
    "direct_score_classification": (
        "src.lineages.classification.direct_score_classification.pipeline",
        "DirectScoreClassificationLineage",
    ),
    "shared_encoder_multi_head": ("src.lineages.classification.shared_encoder_multi_head.pipeline", "SharedEncoderMultiHeadLineage"),
    "dual_branch_feature_fusion": ("src.lineages.classification.dual_branch_feature_fusion.pipeline", "DualBranchFeatureFusionLineage"),
    "query_set_detection": ("src.lineages.detection.query_set_detection.pipeline", "QuerySetDetection"),
    "dense_prediction": ("src.lineages.detection.dense_prediction.pipeline", "DensePrediction"),
    "sequence_grounding": ("src.lineages.detection.sequence_grounding.pipeline", "SequenceGrounding"),
    "three_d_detection": ("src.lineages.detection.three_d_detection.pipeline", "ThreeDDetection"),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "model_registry.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    if "recipe" in record:
        record["components"] = load_json(Path(project_dir) / "registry" / record["recipe"])
    record["model_id"] = model_id
    return record


def build_lineage(record, model_path, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    if record["task"] == "detection":
        spec = record["components"]
        # Company recipes may include the HF id inside weights/. Resolve the
        # local flat layout only for per-model directories, without changing hashes.
        mid = record["model_id"]
        if Path(model_path).name == mid.replace("/", "--"):
            def local_path(value):
                if isinstance(value, dict):
                    return {k: local_path(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [local_path(v) for v in value]
                if not isinstance(value, str):
                    return value
                prefix = "weights/" + mid
                if value == prefix or value.startswith(prefix + "/"):
                    candidate = "weights" + value[len(prefix):]
                elif mid == "ENOT-AutoDL/yolov8s_visdrone" and value == "weights/best.pt":
                    candidate = "weights/enot_neural_architecture_selection_x2/weights/best.pt"
                else:
                    return value
                root = Path(model_path)
                return candidate if not (root / value).exists() and (root / candidate).exists() else value
            record = dict(record, components=local_path(spec))
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
