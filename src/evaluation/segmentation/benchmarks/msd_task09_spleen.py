"""Prepare MSD-Task09-Spleen evaluation ground truth."""

from .manifest import main, write_manifest_ground_truth

__all__ = ["write_manifest_ground_truth"]


if __name__ == "__main__":
    main("msd_task09_spleen")
