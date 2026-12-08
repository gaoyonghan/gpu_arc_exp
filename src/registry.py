from importlib import import_module
from pathlib import Path

from src.config import load_json

LINEAGES = {
    "semantic_segmentation": (
        "src.lineages.segmentation.semantic_segmentation.pipeline",
        "SemanticSegmentationLineage",
    ),
    "instance_panoptic_segmentation": (
        "src.lineages.segmentation.instance_panoptic_segmentation.pipeline",
        "InstancePanopticSegmentationLineage",
    ),
    "foreground_segmentation": (
        "src.lineages.segmentation.foreground_segmentation.pipeline",
        "ForegroundSegmentationLineage",
    ),
    "prompt_segmentation": (
        "src.lineages.segmentation.prompt_segmentation.pipeline",
        "PromptSegmentationPipeline",
    ),
    "temporal_segmentation": (
        "src.lineages.segmentation.temporal_segmentation.pipeline",
        "TemporalSegmentationPipeline",
    ),
    "volume_segmentation": (
        "src.lineages.segmentation.volume_segmentation.pipeline",
        "VolumeSegmentationPipeline",
    ),
    "geospatial_segmentation": (
        "src.lineages.segmentation.geospatial_segmentation.pipeline",
        "GeospatialSegmentationPipeline",
    ),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "model_registry.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    if "recipe" in record:
        record["components"] = load_json(
            Path(project_dir) / "registry" / record["recipe"]
        )
    record["model_id"] = model_id
    return record


def build_lineage(record, model_path, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
