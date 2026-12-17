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
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
