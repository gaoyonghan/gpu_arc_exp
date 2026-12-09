"""Convert the HVPD Chart Identification Subset (CIS.zip)."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from ..ground_truth import write_gt


def chart_targets(archive, image_dir=None):
    classes = {"chart": 0, "just": 1}
    with ZipFile(archive) as images:
        for index, member in enumerate(images.infolist()):
            if member.is_dir():
                continue
            name = Path(member.filename.replace("\\", "/")).name
            target = classes[name.split("_", 1)[0]]
            # The archive contains both chart_image.jpg and chart_image.jpeg.
            image_id = f"cis_{index:05d}"
            if image_dir:
                image_dir.mkdir(parents=True, exist_ok=True)
                with images.open(member) as stream, Image.open(stream) as image:
                    image.convert("RGB").save(image_dir / (image_id + ".png"))
            yield image_id, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--export-images",
        type=Path,
        help="Write matching inference inputs as cis_<index>.png",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(chart_targets(args.archive, args.export_images), args.output)


if __name__ == "__main__":
    main()
