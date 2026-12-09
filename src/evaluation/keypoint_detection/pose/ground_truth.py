"""Load COCO annotations and validate the selected person instances."""

from pathlib import Path

from src.data.keypoint_detection.coco import selected_instances
from src.data.keypoint_detection.io import file_hash, read, require


def load_ground_truth(annotation_path, protocol):
    """Bind a pose prediction protocol to its COCO labels."""
    annotation_path = Path(annotation_path)
    require(
        file_hash(annotation_path) == protocol["annotation"]["sha256"],
        "Annotation hash mismatch")
    annotation = read(annotation_path)
    require(
        set(protocol["image_ids"]) <= {i["id"]
                                       for i in annotation["images"]},
        "Unknown image IDs")
    joint_indices = protocol.get("joint_indices", list(range(17)))
    require(joint_indices in (list(range(17)), list(range(13))),
            "Unsupported joint subset")
    require(
        len(set(protocol["image_ids"])) == len(protocol["image_ids"]),
        "Duplicate image selection")
    expected = selected_instances(annotation, protocol["image_ids"])
    require(protocol["selected_annotation_ids"] == [a["id"] for a in expected],
            "Selected GT instance IDs mismatch")
    return annotation_path, annotation, joint_indices, expected
