"""Convert AnimeDL-2M split lists. raw=0, t2i/inpaint=1. Keep the published relative paths."""

import argparse
import json
from pathlib import Path

from ..ground_truth import write_gt


def targets(manifests, sources):
    for manifest in manifests:
        for sample in json.loads(manifest.read_text()):
            for source in sources:
                paths = (
                    [sample[source]] if source == "raw" else (sample.get(source) or [])
                )
                for path in paths:
                    yield Path(path).with_suffix("").as_posix(), int(source != "raw")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=("raw", "t2i", "inpaint"),
        default=["raw", "t2i", "inpaint"],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.manifests, args.sources), args.output)


if __name__ == "__main__":
    main()
