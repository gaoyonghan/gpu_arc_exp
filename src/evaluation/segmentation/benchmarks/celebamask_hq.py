"""Prepare CelebAMask-HQ evaluation ground truth."""

from .manifest import main, write_manifest_ground_truth

__all__ = ["write_manifest_ground_truth"]


if __name__ == "__main__":
    main("celebamask_hq")
