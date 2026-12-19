from importlib import import_module

from src.pipeline import segmentation

from .manifest import ManifestDataset


def prepare_ground_truth(config, output):
    benchmark = import_module(f"{__name__}.{config['benchmark']}")
    source = config["ground_truth_source"]
    if "dataset" in source:
        dataset = ManifestDataset.from_config(source)
        return benchmark.write_manifest_ground_truth(
            dataset, output, source.get("max_images")
        )
    options = {
        key: segmentation.project_path(value)
        if key in {"labels_dir", "archive_path"}
        else value
        for key, value in source.items()
    }
    return benchmark.write_ground_truth(output=output, **options)
