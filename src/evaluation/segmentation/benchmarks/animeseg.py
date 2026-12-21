"""Generate AnimeSeg labels with the same transform as the input images."""

from src.lineages.segmentation.components.preprocessors import load_validation_tensors

from .. import ground_truth
from . import manifest


def write_manifest_ground_truth(dataset, output, max_images=None):
    def rows():
        count = len(dataset) if max_images is None else min(len(dataset), max_images)
        for index in range(count):
            _, target = load_validation_tensors(dataset, index)
            payload = {"mask": target}
            payload.update(
                categories={0: "background", 1: "foreground"}, foreground_id=1
            )
            yield dataset.identifiers[index], payload

    return ground_truth.write_gt(rows(), output)


if __name__ == "__main__":
    manifest.main("animeseg")
