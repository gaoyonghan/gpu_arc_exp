"""Convert dataset assets to masks using the dataset's evaluation label space."""

import csv
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_api

from src.lineages.segmentation.components.masks import encode_array, encode_instances

from . import cityscapes

ATR_NAMES = (
    "background",
    "hat",
    "hair",
    "sunglasses",
    "upper-clothes",
    "skirt",
    "pants",
    "dress",
    "belt",
    "left-shoe",
    "right-shoe",
    "face",
    "left-leg",
    "right-leg",
    "left-arm",
    "right-arm",
    "bag",
    "scarf",
)
COMMON_NAMES = (
    "background",
    "face",
    "hair",
    "top",
    "dress",
    "skirt",
    "pants",
    "belt",
    "bag",
    "hat",
    "scarf",
    "glasses",
    "arms",
    "legs",
    "feet",
)
ATR_COMMON = np.asarray([0, 9, 2, 11, 3, 5, 6, 4, 7, 14, 14, 1, 13, 13, 12, 12, 8, 10])
FACE_PARTS = (
    "skin",
    "nose",
    "eye_g",
    "l_eye",
    "r_eye",
    "l_brow",
    "r_brow",
    "l_ear",
    "r_ear",
    "mouth",
    "u_lip",
    "l_lip",
    "hair",
    "hat",
    "ear_r",
    "neck_l",
    "neck",
    "cloth",
)
BINARY_CLASSES = ("background", "foreground")
ALPHA_DATASETS = {"P3M-10k", "PPM-100", "AnimeSeg", "Teeth"}
INSTANCE_DATASETS = {"COCO", "Manga109", "PCB-Defect", "Pothole"}
VOLUME_DATASETS = {"CAMUS", "MSD-Task09-Spleen", "OCTA"}


def _instance(annotation, shape):
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        segmentation = mask_api.merge(mask_api.frPyObjects(segmentation, *shape))
    elif isinstance(segmentation["counts"], list):
        segmentation = mask_api.frPyObjects(segmentation, *shape)
    if isinstance(segmentation["counts"], bytes):
        segmentation = dict(segmentation, counts=segmentation["counts"].decode("ascii"))
    return {
        "category_id": annotation["category_id"],
        "segmentation": segmentation,
        "area": annotation.get("area", int(mask_api.area(segmentation))),
        "iscrowd": annotation.get("iscrowd", 0),
    }


class Labels:
    def __init__(self, dataset):
        self.dataset = dataset
        self.name = dataset.name
        self.protocol = dataset.protocol
        self.view = self.protocol.get("label_view", "native")

    @cached_property
    def palette(self):
        path = self.dataset.root / "source_metadata/class_dict.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return {
                row["name"].strip(): tuple(int(row[key]) for key in "rgb")
                for row in csv.DictReader(stream, skipinitialspace=True)
            }

    @cached_property
    def classes(self):
        names = {
            "ADE20K": [f"ade20k_{i}" for i in range(1, 151)],
            "ATR": ATR_NAMES if self.view == "native" else COMMON_NAMES,
            "CelebAMask-HQ": ("background", *FACE_PARTS),
            "Oxford-IIIT-Pet": ("pet", "background", "border"),
            "CAMUS": ("background", "lv_endo", "myocardium", "left_atrium"),
        }
        if self.name == "Cityscapes":
            return cityscapes.CLASS_NAMES
        if self.name == "Fashion":
            return self.dataset.json("id2label.json")
        if self.name == "SemanticDrone":
            return dict(enumerate(self.palette))
        return dict(enumerate(names.get(self.name, BINARY_CLASSES)))

    @property
    def foreground(self):
        return 1 if tuple(self.classes.values()) == BINARY_CLASSES else None

    def __call__(self, index):
        row = self.dataset.rows[index]
        assets = self.dataset.assets(index)
        metadata = row.get("metadata", {})
        if self.name in INSTANCE_DATASETS:
            return self.coco(row, assets)
        if self.name in VOLUME_DATASETS:
            array = self.volume(assets)
        elif self.name == "UKI-Flood":
            raw = self.dataset.raster(assets["mask"][0])
            array = np.where(np.isin(raw, [0, 1]), raw, 255)
        elif self.name == "PhraseCut":
            array = self.phrase(assets, metadata)
        elif self.name == "CelebAMask-HQ":
            array = self.face(assets)
        elif assets["image_and_mask_float32"]:
            with np.load(
                self.dataset.root / assets["image_and_mask_float32"][0]["path"]
            ) as data:
                array = data["mask"].squeeze(-1) >= self.protocol.get(
                    "gt_threshold", 0.5
                )
        elif self.name == "CASIA2" and metadata.get("label") == 0:
            with self.dataset.image(assets["image"][0]) as img:
                array = np.zeros((img.height, img.width), dtype=np.uint8)
            if size := self.protocol.get("label_size"):
                array = np.zeros((size[1], size[0]), dtype=np.uint8)
        else:
            asset = (assets["mask"] or assets["ground_truth"])[0]
            with self.dataset.image(asset) as mask:
                if size := self.protocol.get("label_size"):
                    if self.name == "Teeth":
                        mask = mask.convert("L").resize(size, Image.Resampling.LANCZOS)
                    else:
                        mask = mask.resize(size, Image.Resampling.NEAREST)
                elif self.name in {"CASIA2", "DF2023"}:
                    with self.dataset.image(assets["image"][0]) as original:
                        if mask.size != original.size:
                            mask = mask.resize(original.size, Image.Resampling.NEAREST)
                raw = np.asarray(mask.convert("L") if self.foreground else mask)
                array = self.decode(raw)

        axes = "TYX" if self.name == "CAMUS" else None
        payload = encode_array(array.astype(np.uint8), axes)
        payload.update(categories=self.classes, foreground_id=self.foreground)
        return payload

    def decode(self, raw):
        if self.name == "ADE20K":
            return np.where((raw >= 1) & (raw <= 150), raw - 1, 255)
        if self.name == "Cityscapes":
            return cityscapes.decode_target(raw)
        if self.name == "Oxford-IIIT-Pet":
            return raw - 1
        if self.name == "ATR" and self.view != "native":
            valid = raw != 255
            if self.view == "atr_human24_common15":
                valid &= raw != 8
            return np.where(valid, ATR_COMMON[np.where(valid, raw, 0)], 255)
        if self.name == "Fashion":
            return np.where(raw == 0, 255, raw)
        if self.name == "SemanticDrone" and raw.ndim == 3:
            result = np.full(raw.shape[:2], 255, dtype=np.uint8)
            for index, color in enumerate(self.palette.values()):
                result[np.all(raw[..., :3] == color, axis=-1)] = index
            return result
        if self.name in ALPHA_DATASETS:
            alpha = raw / 255.0
            threshold = self.protocol.get(
                "gt_threshold", 0.25 if self.name == "Teeth" else 0.5
            )
            return alpha > threshold if self.name == "Teeth" else alpha >= threshold
        if self.foreground:
            default = (
                30
                if self.name in {"CASIA2", "DF2023"}
                else 0
                if self.name == "BUSI"
                else 127
            )
            return raw > self.protocol.get("gt_threshold", default)
        return raw

    def phrase(self, assets, metadata):
        record = self.dataset.phrase(assets, metadata)
        with self.dataset.image(assets["image"][0]) as image:
            canvas = Image.new("1", image.size)
        draw = ImageDraw.Draw(canvas)
        for instance in record["Polygons"]:
            for polygon in instance:
                points = [(int(x), int(y)) for x, y in polygon]
                if len(points) == 2:
                    draw.line(points, fill=1)
                elif len(points) > 2:
                    draw.polygon(points, fill=1)
        return np.asarray(canvas)

    def face(self, assets):
        parts = {
            Path(a["path"]).stem.split("_", 1)[1]: a for a in assets["component_mask"]
        }
        result = None
        for label, part in enumerate(FACE_PARTS, start=1):
            if part in parts:
                with self.dataset.image(parts[part], "L") as image:
                    if result is None:
                        result = np.zeros((image.height, image.width), dtype=np.uint8)
                    result[np.asarray(image) > 0] = label
        return result

    def volume(self, assets):
        if self.name != "CAMUS":
            target, _ = self.dataset.volume(assets["mask"][0])
            return target == 1 if self.name == "MSD-Task09-Spleen" else target > 0
        _, metadata = self.dataset.camus_frames(assets)
        target, _ = self.dataset.volume(assets["mask_sequence"][0])
        target = target[metadata["original_indices"]].astype(np.uint8)
        ed, _ = self.dataset.volume(assets["ed_mask"][0])
        es, _ = self.dataset.volume(assets["es_mask"][0])
        target[0], target[-1] = ed.squeeze(), es.squeeze()
        role = self.protocol.get("gt_role", "endpoints")
        if role == "es":
            target[:-1] = 255
        elif role == "endpoints":
            target[1:-1] = 255
        return target

    def coco(self, row, assets):
        metadata = row.get("metadata", {})
        image_id = metadata.get("annotation_image_id", metadata.get("image_id"))
        if image_id is None:
            image_id = int(row["source_sample_id"])
        instance_asset = next(
            (
                asset
                for asset in row["assets"]
                if asset["role"] in {"instance_annotations", "ground_truth_annotations"}
                or asset["path"].endswith("_annotations.coco.json")
            ),
            None,
        )
        path = instance_asset["path"]
        images, records = self.dataset.coco(path)
        image = images[image_id]
        shape = image["height"], image["width"]
        categories = self.dataset.json(path)["categories"]
        if self.name == "Manga109":
            categories = [entry for entry in categories if entry["name"] == "bubble"]
        classes = {entry["id"]: entry["name"] for entry in categories}
        instances = [
            _instance(annotation, shape)
            for annotation in records[image_id]
            if annotation["category_id"] in classes and annotation.get("segmentation")
        ]
        if self.view != "panoptic_semantic":
            return dict(encode_instances(instances, shape), categories=classes)
        panoptic_path = assets["panoptic_annotations"][0]["path"]
        _, annotations = self.dataset.coco(panoptic_path)
        with self.dataset.image(assets["ground_truth"][0], "RGB") as image:
            rgb = np.asarray(image, dtype=np.int32)
        ids = rgb[..., 0] + rgb[..., 1] * 256 + rgb[..., 2] * 65536
        segments = annotations[image_id][0]["segments_info"]
        target = np.full(ids.shape, 255, dtype=np.uint8)
        for segment in segments:
            target[ids == segment["id"]] = segment["category_id"]
        classes = {
            entry["id"]: entry["name"]
            for entry in self.dataset.json(panoptic_path)["categories"]
        }
        return dict(
            encode_array(target),
            categories=classes,
            foreground_id=None,
            instances=instances,
            instance_categories={entry["id"]: entry["name"] for entry in categories},
            segments_info=segments,
            segment_ids=encode_array(ids),
        )
