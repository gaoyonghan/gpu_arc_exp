"""Prepare UKI-Flood evaluation ground truth."""

from .manifest import main, write_manifest_ground_truth

__all__ = ["write_manifest_ground_truth"]


if __name__ == "__main__":
    main("uki_flood")
