"""Prepare CHASE_DB1 evaluation ground truth."""

from .manifest import main, write_manifest_ground_truth

__all__ = ["write_manifest_ground_truth"]


if __name__ == "__main__":
    main("chase_db1")
