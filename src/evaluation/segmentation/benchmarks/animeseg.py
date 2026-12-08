"""Prepare ground truth on the augmented AnimeSeg validation grid."""

from src.evaluation.segmentation.ground_truth import write_gt
from src.lineages.segmentation.binary_segmentation.anime import load_validation_tensors
from src.lineages.segmentation.components.masks import encode_array

from .manifest import main


def write_manifest_ground_truth(dataset, output, max_images=None):
    def rows():
        count = len(dataset) if max_images is None else min(len(dataset), max_images)
        for index in range(count):
            _, target = load_validation_tensors(dataset, index)
            payload = encode_array(target)
            payload.update(
                categories={0: "background", 1: "foreground"}, foreground_id=1
            )
            yield dataset.identifiers[index], payload

    return write_gt(rows(), output)


if __name__ == "__main__":
    main("animeseg")
