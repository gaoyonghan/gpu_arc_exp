"""Prepare PCB-Defect evaluation ground truth."""

from .coco import write_ground_truth, write_manifest_ground_truth
from .manifest import main

__all__ = ["write_ground_truth", "write_manifest_ground_truth"]


if __name__ == "__main__":
    main("pcb_defect")
