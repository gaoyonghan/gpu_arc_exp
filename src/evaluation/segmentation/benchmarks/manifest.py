"""Read inference inputs and frozen sample IDs from a prepared dataset split."""

import argparse
import json
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.config import load_json
from src.evaluation.segmentation import benchmarks
from src.lineages.segmentation.contracts import Sample
from src.pipeline import segmentation

from .. import ground_truth
from . import animeseg
from .protocol import Labels

try:
    import rasterio
except ImportError:
    rasterio = None

try:
    import tifffile
except ImportError:
    tifffile = None

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None


class ManifestDataset:
    def __init__(self, name, root, splits, protocol=None):
        self.name = name
        self.root = segmentation.project_path(root) / name
        self.protocol = protocol or {}
        splits = {splits} if isinstance(splits, str) else set(splits)
        manifest = self.root / "evaluation_samples.jsonl"
        with manifest.open(encoding="utf-8") as stream:
            self.rows = [
                row
                for line in stream
                if line.strip() and (row := json.loads(line))["split"] in splits
            ]
        names = [self._identifier(row) for row in self.rows]
        duplicate_counts = Counter(names)
        occurrences = Counter()
        self.identifiers = []
        for identifier in names:
            occurrences[identifier] += 1
            if duplicate_counts[identifier] > 1:
                identifier = f"{identifier}_{occurrences[identifier]}"
            self.identifiers.append(identifier)
        self._json = {}
        self._coco = {}

    @classmethod
    def from_config(cls, config):
        return cls(
            config["dataset"],
            config["dataset_root"],
            config["split"],
            config.get("protocol"),
        )

    def _identifier(self, row):
        # Preserve the image-tree convention for Cityscapes and archived COCO splits.
        if self.name in {"Cityscapes", "COCO", "PCB-Defect", "Manga109", "Pothole"}:
            image = Path(next(a["path"] for a in row["assets"] if a["role"] == "image"))
            if self.name in {"Cityscapes", "Manga109"}:
                image = Path(*image.parts[-2:])
            else:
                image = Path(image.name)
            return segmentation.sample_id(image, ".")
        name = row["sample_id"].split(":", 1)[-1].replace(":", "/")
        if self.name == "ToonOut":
            return segmentation.sample_id(name, ".")
        return segmentation.sample_id(f"{name}.json", ".")

    def __len__(self):
        return len(self.rows)

    def assets(self, index):
        groups = defaultdict(list)
        for asset in self.rows[index]["assets"]:
            groups[asset["role"]].append(asset)
        return groups

    def image(self, asset, mode=None):
        path = self.root / asset["path"]
        source = path
        if member := asset.get("archive_member"):
            if path.suffix == ".zip":
                with ZipFile(path) as archive:
                    source = BytesIO(archive.read(member))
            else:
                with (
                    tarfile.open(path) as archive,
                    archive.extractfile(member) as entry,
                ):
                    source = BytesIO(entry.read())
        with Image.open(source) as image:
            return image.convert(mode) if mode else image.copy()

    def json(self, name):
        if name not in self._json:
            self._json[name] = json.loads(
                (self.root / name).read_text(encoding="utf-8-sig")
            )
        return self._json[name]

    def coco(self, name):
        if name not in self._coco:
            document = self.json(name)
            annotations = defaultdict(list)
            for annotation in document["annotations"]:
                annotations[annotation["image_id"]].append(annotation)
            self._coco[name] = (
                {im["id"]: im for im in document["images"]},
                annotations,
            )
        return self._coco[name]

    def volume(self, asset):
        if sitk is None:
            raise ImportError("Reading medical volumes requires SimpleITK")

        image = sitk.ReadImage(str(self.root / asset["path"]))
        return sitk.GetArrayFromImage(image), {
            "spacing_zyx": list(image.GetSpacing()[::-1]),
            "origin": list(image.GetOrigin()),
            "direction": list(image.GetDirection()),
            "axis_order": "zyx",
            "native_dimension": image.GetDimension(),
        }

    def camus_frames(self, assets):
        frames, metadata = self.volume(assets["image_sequence"][0])
        ed, _ = self.volume(assets["ed_image"][0])
        if np.array_equal(frames[0], ed.squeeze()):
            order = list(range(len(frames)))
        elif np.array_equal(frames[-1], ed.squeeze()):
            order = list(range(len(frames) - 1, -1, -1))
        else:
            raise ValueError("CAMUS diastole image must match a sequence endpoint")
        return frames[order], dict(
            metadata,
            axis_order="time_y_x",
            original_indices=order,
            spacing_yx_mm=metadata["spacing_zyx"][-2:],
        )

    def raster(self, asset, image_input=False):
        path = self.root / asset["path"]
        if rasterio is None:
            if tifffile is None:
                raise ImportError("Reading TIFF files requires rasterio or tifffile")

            array = tifffile.imread(path)
            if image_input and array.shape[-1] == 9:
                array = array.transpose(2, 0, 1)
            return array
        with rasterio.open(path) as source:
            return source.read(masked=True).filled(0) if image_input else source.read(1)

    def phrase(self, assets, metadata):
        return self.json(assets["annotation"][0]["path"])[
            metadata["annotation_record_index"]
        ]

    def load(self, index):
        row = self.rows[index]
        assets = self.assets(index)
        metadata = dict(
            row.get("metadata", {}),
            dataset_id=self.name,
            split=row["split"],
            dataset_root=str(self.root),
        )
        for role, files in assets.items():
            metadata[f"{role}_path"] = str(self.root / files[0]["path"])
        if self.name == "CAMUS":
            image, geometry = self.camus_frames(assets)
            metadata.update(geometry)
            if self.protocol.get("prompt") == "ed_mask":
                ed, _ = self.volume(assets["ed_mask"][0])
                metadata.update(
                    prompt_masks=ed.squeeze(),
                    prompt_frame_index=0,
                    prompt_source="ground_truth_oracle",
                )
        elif self.name in {"OCTA", "MSD-Task09-Spleen"}:
            image, geometry = self.volume(assets["image"][0])
            metadata.update(geometry)
        elif self.name == "UKI-Flood":
            image = self.raster(assets["image"][0], image_input=True)
            metadata.update(native_band_count=9, axis_order="cyx")
        elif self.name == "AnimeSeg":
            tensor, _ = animeseg.load_validation_tensors(self, index)
            image = tensor.numpy()
            metadata.update(axis_order="cyx", image_encoding="float32_rgb_chw_0_1")
        elif assets["image_and_mask_float32"]:
            with np.load(
                self.root / assets["image_and_mask_float32"][0]["path"]
            ) as data:
                image = data["image"]
            metadata["image_encoding"] = "float32_rgb_hwc_0_1"
        else:
            image = self.image(assets["image"][0], "RGB")

        if prompt := self.protocol.get("text_prompt"):
            metadata.update(text_prompt=prompt, prompt_source="protocol_fixed_text")
        if self.name == "PhraseCut":
            record = self.phrase(assets, metadata)
            metadata.update(
                text_prompt=record["phrase"], prompt_source="dataset_human_phrase"
            )
        if self.protocol.get("prompt") == "gt_box":
            with self.image(assets["mask"][0], "L") as mask:
                ys, xs = np.where(np.asarray(mask) > 0)
            exclusive = int(self.protocol.get("box_max_exclusive", False))
            metadata.update(
                boxes_xyxy=[
                    [
                        int(xs.min()),
                        int(ys.min()),
                        int(xs.max()) + exclusive,
                        int(ys.max()) + exclusive,
                    ]
                ]
                if xs.size
                else [],
                box_max_exclusive=bool(exclusive),
                prompt_source="ground_truth_oracle",
            )
        return Sample(self.identifiers[index], image, metadata)


def write_manifest_ground_truth(dataset, output, max_images=None):
    labels = Labels(dataset)
    size = len(dataset) if max_images is None else min(max_images, len(dataset))
    rows = ((dataset.identifiers[index], labels(index)) for index in range(size))
    return ground_truth.write_gt(rows, output)


def main(benchmark):
    parser = argparse.ArgumentParser(description=f"Generate {benchmark} masks")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-images", type=int)
    args = parser.parse_args()
    config = load_json(args.config)
    if config["benchmark"] != benchmark:
        parser.error(f"The evaluation config must use benchmark {benchmark!r}")

    path = args.output or segmentation.project_path(config["ground_truth"])
    if args.max_images is not None:
        config["ground_truth_source"]["max_images"] = args.max_images
    count = benchmarks.prepare_ground_truth(config, path)
    print(f"Ground truth written for {count} samples: {path}")
