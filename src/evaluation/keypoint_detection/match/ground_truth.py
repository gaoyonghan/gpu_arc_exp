"""Reconstruct and verify the HPatches image pairs for a prediction bundle."""

from src.data.keypoint_detection.hpatches import SCHEMA, manifest as matching_manifest
from src.data.keypoint_detection.io import canonical_hash


def load_ground_truth(dataset, bundle, protocol):
    """Bind the bundle to the original images and homographies."""
    if bundle["schema"] != SCHEMA or bundle[
            "protocol_sha256"] != canonical_hash(protocol):
        raise ValueError("Schema/protocol mismatch")
    expected = matching_manifest(dataset, protocol["all_sequences"],
                                 protocol["limit_pairs"])
    if expected != bundle["pairs"]:
        raise ValueError(
            "Dataset content/coverage differs from inference manifest")
    return expected
