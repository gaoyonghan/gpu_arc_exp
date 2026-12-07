from src.config import ROOT, read_json
from src.lineages.depth_estimation.single_image_depth.pipeline import DepthPipeline

LINEAGES = {"single_image_depth": DepthPipeline}


def load_model_record(model_id):
    registry_dir = ROOT / "registry"
    record = read_json(registry_dir / "model_registry.json")[model_id]
    return {**record, "components": read_json(registry_dir / record["recipe"])}


def build_lineage(record, model_path, backend):
    return LINEAGES[record["lineage"]](record["components"], model_path, backend)
