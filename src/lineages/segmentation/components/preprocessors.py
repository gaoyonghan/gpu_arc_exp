"""Composable image, prompt, volume and video transforms. Sizes are (height, width)."""

import hashlib
import json
import random
import tarfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import transformers
from PIL import Image, ImageOps
from torch.nn.functional import interpolate
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as transforms

from src.data.image_folder import (
    IMAGE_SUFFIXES,
    list_images,
    load_rgb_images,
    sample_id,
)
from src.runtime.tensorflow_backend import tf

from ..contracts import Sample, bind, operations

try:
    from monai.data import MetaTensor
    from monai.transforms import (
        Compose,
        CropForegroundd,
        Invertd,
        Orientationd,
        ScaleIntensityRanged,
        Spacingd,
    )
except ImportError:
    MetaTensor = None

try:
    import nibabel
except ImportError:
    nibabel = None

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


PROJECT_ROOT = Path(__file__).resolve().parents[4]


def project_path(path):
    return PROJECT_ROOT / Path(path).expanduser()


def as_array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def convert_color(value, mode=None, order=None, axis=-1, exif_transpose=False):
    if exif_transpose:
        value = ImageOps.exif_transpose(value)
    if mode:
        if not isinstance(value, Image.Image):
            value = Image.fromarray(np.asarray(value))
        value = value.convert(mode)
    if order is not None:
        value = np.asanyarray(value)
        if value.shape[axis] != len(order):
            raise ValueError("Input channels do not match the configured band order")
        value = value.take(order, axis=axis)
    return value


def convert_dtype(value, dtype):
    if hasattr(value, "detach"):
        return value.to(getattr(torch, dtype))
    return np.asarray(value, dtype=dtype)


def reshape(value, squeeze=None, unsqueeze=None, shape=None):
    if not hasattr(value, "detach"):
        value = np.asarray(value)
    if shape is not None:
        value = value.reshape(shape)
    if squeeze is not None:
        axes = [squeeze] if isinstance(squeeze, int) else squeeze
        for axis in sorted({a % value.ndim for a in axes}, reverse=True):
            if value.shape[axis] != 1:
                raise ValueError(f"Cannot squeeze {value.shape} at axis {axis}")
            value = value.squeeze(axis)
    if unsqueeze is not None:
        value = (
            value.unsqueeze(unsqueeze)
            if hasattr(value, "detach")
            else np.expand_dims(value, unsqueeze)
        )
    return value


def transpose(value, axes):
    return (
        value.permute(*axes) if hasattr(value, "detach") else np.transpose(value, axes)
    )


def normalize(
    value,
    scale=1.0,
    offset=0.0,
    divisor=1.0,
    mean=0.0,
    std=1.0,
    axis=-1,
    method="standard",
    percentiles=None,
    invalid_value=None,
    implementation="numpy",
    device=None,
    stats_dtype="float32",
):
    if implementation == "torch":
        if method != "standard" or not divisor:
            raise ValueError(
                "Torch normalization requires standard mode and a nonzero divisor"
            )
        data = torch.as_tensor(value, dtype=torch.float32, device=device)
        if invalid_value is not None:
            data = torch.nan_to_num(
                data, nan=invalid_value, posinf=invalid_value, neginf=invalid_value
            )
        scaled = data / divisor * scale + offset
        if np.isscalar(mean) and np.isscalar(std) and mean == 0 and std == 1:
            return scaled
        shape = [1] * data.ndim
        shape[axis] = -1
        average = torch.as_tensor(
            mean, device=device, dtype=getattr(torch, stats_dtype)
        ).reshape(shape)
        deviation = torch.as_tensor(std, device=device, dtype=average.dtype).reshape(
            shape
        )
        if (deviation == 0).any():
            raise ValueError("Invalid normalization divisor")
        return ((scaled - average) / deviation).float()
    if implementation != "numpy":
        raise ValueError(implementation)
    data = as_array(value).astype(np.float32, copy=False)
    if invalid_value is not None:
        if np.ma.isMaskedArray(value):
            data = value.filled(invalid_value).astype(np.float32)
        data = np.nan_to_num(
            data, nan=invalid_value, posinf=invalid_value, neginf=invalid_value
        )
    if not np.isfinite(data).all():
        raise ValueError("Non-finite input")
    if method in ("percentile", "minmax"):
        low, high = (
            np.percentile(data, percentiles)
            if method == "percentile"
            else (data.min(), data.max())
        )
        if high <= low:
            return np.zeros_like(data)
        return np.clip((data - np.float32(low)) / np.float32(high - low), 0, 1)
    if method != "standard":
        raise ValueError(method)

    def channels(x):
        arr = np.asarray(x, dtype=stats_dtype)
        shape = [1] * data.ndim
        shape[axis] = arr.size
        return arr.reshape(shape)

    if divisor == 0 or np.any(np.asarray(std) == 0):
        raise ValueError("Invalid normalization divisor")
    result = ((data / divisor * scale + offset) - channels(mean)) / channels(std)
    return result.astype(np.float32, copy=False)


def resize(
    value,
    size=None,
    *,
    shortest_edge=None,
    longest_edge=None,
    divisor=1,
    rounding="round",
    interpolation="bilinear",
    implementation="pil",
    align_corners=False,
    context=None,
    use_input_shape=False,
):
    if use_input_shape:
        shape = context.geometry["input_shape"]
        if all(isinstance(x, int) and x > 0 for x in shape):
            size = shape
    if size == "original":
        size = context.size[-2:]
    if size is None:
        h, w = as_array(value).shape[:2]
        ratio = shortest_edge / min(h, w) if shortest_edge else longest_edge / max(h, w)
        if longest_edge:
            ratio = min(ratio, longest_edge / max(h, w))
        fn = {"round": round, "floor": int}[rounding]
        size = [max(1, fn(x * ratio / divisor)) * divisor for x in (h, w)]
    h, w = [size, size] if isinstance(size, int) else size
    if implementation == "torch":
        tensor = (
            value
            if isinstance(value, torch.Tensor)
            else torch.tensor(np.ascontiguousarray(value))
        )
        tensor = tensor.float()
        opts = (
            {}
            if interpolation.startswith("nearest") or interpolation == "area"
            else {"align_corners": align_corners}
        )
        result = interpolate(
            tensor.reshape(-1, 1, *tensor.shape[-2:]),
            size=(h, w),
            mode=interpolation,
            **opts,
        )
        return result.reshape(*tensor.shape[:-2], h, w)
    if implementation == "tensorflow":
        if tf is None:
            raise ImportError("The TensorFlow backend requires tensorflow")

        return tf.image.resize(np.asarray(value), (h, w), method=interpolation)
    if implementation == "cv2":
        flag = {
            "area": cv2.INTER_AREA,
            "bilinear": cv2.INTER_LINEAR,
            "nearest": cv2.INTER_NEAREST,
            "bicubic": cv2.INTER_CUBIC,
        }[interpolation]
        return cv2.resize(as_array(value), (w, h), interpolation=flag)
    if implementation != "pil":
        raise ValueError(implementation)
    image = (
        value if isinstance(value, Image.Image) else Image.fromarray(as_array(value))
    )
    return image.resize((w, h), Image.Resampling[interpolation.upper()])


def pad(image, padding, value=0):
    top, left, bottom, right = padding
    data = np.asarray(image)
    return np.pad(
        data,
        [(top, bottom), (left, right)] + [(0, 0)] * (data.ndim - 2),
        constant_values=value,
    )


def letterbox(image, *, context, size, stride=None, value=0, rounding="round"):
    h, w = context.size
    ratio = size / max(h, w)
    fn = {"round": round, "floor": int}[rounding]
    rh, rw = max(1, fn(h * ratio)), max(1, fn(w * ratio))
    dh, dw = size - rh, size - rw
    if stride:
        dh, dw = dh % stride, dw % stride
    top, left = dh // 2, dw // 2
    context.geometry.update(
        crop=(top, left, rh, rw), gain=ratio, padded=(rh + dh, rw + dw)
    )
    data = resize(image, size=(rh, rw), implementation="cv2")
    return pad(data, (top, left, dh - top, dw - left), value)


def crop(image, *, context, unpad=False, box=None):
    if unpad:
        if "crop" not in context.geometry:
            return image
        box = context.geometry["crop"]
    top, left, h, w = box
    return as_array(image)[top : top + h, left : left + w]


def prepare_text(_, *, context, default=None):
    text = context.sample.metadata.get("text_prompt", default)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Nonempty text_prompt required")
    return text


def prepare_boxes(
    _, *, context, optional=False, oracle_padding=0, rng=None, format="xyxy"
):
    data = context.sample.metadata
    if optional and "boxes_xyxy" not in data:
        return None
    boxes = np.asarray(data.get("boxes_xyxy"), dtype=np.float32)
    if boxes.shape == (0,):
        context.empty = True
        return []
    h, w = context.size
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not np.isfinite(boxes).all()
        or np.any(boxes[:, 2:] <= boxes[:, :2])
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] > [w, h])
    ):
        raise ValueError(
            "boxes_xyxy must contain valid image coordinates in an N by 4 array"
        )
    if oracle_padding and data.get("prompt_source") == "ground_truth_oracle":
        padded = []
        for x, y, r, b in boxes:
            lpad, rpad, tpad, bpad = (rng.randint(0, oracle_padding) for _ in range(4))
            padded.append(
                [
                    max(0, int(x) - lpad),
                    max(0, int(y) - tpad),
                    min(w - 1, int(r) + rpad),
                    min(h - 1, int(b) + bpad),
                ]
            )
        return padded
    if format == "normalized_cxcywh":
        return [
            [(x + r) / (2 * w), (y + b) / (2 * h), (r - x) / w, (b - y) / h]
            for x, y, r, b in boxes
        ]
    return boxes.tolist()


def prepare_video(value, *, context):
    video = np.asarray(value)
    if (
        not video.size
        or not np.isfinite(video).all()
        or video.min() < 0
        or video.max() > 255
    ):
        raise ValueError("Video expects TYX intensities in [0,255]")
    if len(context.sample.metadata.get("original_indices", video)) != len(video):
        raise ValueError("Frame indices must match video length")
    return video.astype(np.uint8, copy=False)


def prepare_mask(_, *, context, classes):
    mask = np.asarray(context.sample.metadata.get("prompt_masks"))
    if mask.shape != context.size[1:] or set(np.unique(mask)) - {0} != set(classes):
        raise ValueError(
            f"First-frame mask must match frames and contain classes {classes}"
        )
    return {label: mask == label for label in classes}


def transform_volume(value, *, context, crop_margin, spacing_xyz_mm, hu_min, hu_max):
    if MetaTensor is None:
        raise ImportError("Volume transforms require MONAI")

    metadata = context.sample.metadata
    affine = metadata.get("affine")
    if affine is None and metadata.get("image_path"):
        if nibabel is None:
            raise ImportError("Reading an affine from a NIfTI file requires nibabel")

        affine = nibabel.load(metadata["image_path"]).affine
    if affine is None and metadata.get("spacing_zyx") is not None:
        affine = np.diag([*reversed(metadata["spacing_zyx"]), 1.0])
    if np.shape(affine) != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected an XYZ affine or spacing_zyx")
    transform = Compose(
        [
            CropForegroundd(
                keys="image", source_key="image", margin=crop_margin, allow_smaller=True
            ),
            Spacingd(
                keys="image", pixdim=spacing_xyz_mm, mode="bilinear", align_corners=True
            ),
            ScaleIntensityRanged(
                keys="image",
                a_min=hu_min,
                a_max=hu_max,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            Orientationd(keys="image", axcodes="RAS"),
        ]
    )
    volume = MetaTensor(
        np.ascontiguousarray(value.transpose(2, 1, 0)[None], dtype=np.float32),
        affine=np.array(affine),
    )
    transformed = transform({"image": volume})
    context.geometry.update(
        transformed=transformed,
        restore=Invertd(
            keys="pred",
            orig_keys="image",
            transform=transform,
            nearest_interp=True,
            to_tensor=True,
        ),
    )
    return transformed["image"]


def _processor(
    root,
    processor_class,
    config,
    wrapper=None,
    tokenizer_class=None,
    tokenizer_path=None,
):
    args = {}
    if tokenizer_path:
        path = root / tokenizer_path
        if "repo_path" in config:
            config = dict(config, repo_path=str(path))
        args["tokenizer"] = getattr(transformers, tokenizer_class).from_pretrained(
            path, local_files_only=True
        )
    image = getattr(transformers, processor_class)(**config)
    return (
        getattr(transformers, wrapper)(image_processor=image, **args)
        if wrapper
        else image
    )


def hf_processor(image, *, context, processor, arguments):
    context.processor = processor
    prompts = {k: [v] for k, v in context.inputs.items()}
    return dict(processor(images=[image], return_tensors="pt", **prompts, **arguments))


OPERATIONS = {
    fn.__name__: fn
    for fn in (
        convert_color,
        resize,
        pad,
        letterbox,
        crop,
        normalize,
        transpose,
        convert_dtype,
        reshape,
        prepare_text,
        prepare_boxes,
        prepare_mask,
        transform_volume,
        prepare_video,
        hf_processor,
    )
}


def build_preprocessor(spec, root, device=None):
    branches = {}
    use_input_shape = False
    # Prompt branches feed the image processor, regardless of JSON key order.
    for key in sorted(spec, key=lambda k: k == "pixels"):
        steps = spec[key]
        branch = branches[key] = []
        for fn, kw in operations(steps, OPERATIONS):
            if fn == hf_processor:
                args = kw.pop("arguments", {})
                kw = {"processor": _processor(root, **kw), "arguments": args}
            elif fn == normalize and kw.get("implementation") == "torch":
                kw["device"] = device
            elif fn == prepare_boxes:
                kw["rng"] = random.Random(kw.pop("seed", None))
            elif fn == resize and kw.get("use_input_shape"):
                use_input_shape = True
            branch.append(bind(fn, kw))

    def preprocess(context, model):
        if use_input_shape:
            context.geometry["input_shape"] = model.get_inputs()[0].shape[-2:]
        sample = context.sample
        for name, branch in branches.items():
            value = sample.image
            if not (
                name == "pixels"
                and sample.metadata.get("image_encoding") == "float32_rgb_chw_0_1"
            ):
                for transform in branch:
                    value = transform(value, context)
                    if context.empty:
                        return
            if isinstance(value, dict) and context.processor is not None:
                context.inputs.clear()
                context.inputs.update(value)
            else:
                context.inputs[name] = value

    return preprocess


def prepare_batch(batch, model, spec, runtime):
    """Pack direct model inputs with the graph's names, dtype and batch axis."""
    backend = spec["backend"]
    if backend == "onnx":
        (source,) = model.get_inputs()
        dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[
            source.type
        ]
        pixels = np.stack([c.inputs["pixels"] for c in batch])
        return {source.name: pixels.astype(dtype, copy=False)}
    if backend == "tensorflow":
        if tf is None:
            raise ImportError("The TensorFlow backend requires tensorflow")
        pixels = tf.stack([c.inputs["pixels"] for c in batch])
        if spec.get("adapter") == "signature":
            ((name, info),) = model.structured_input_signature[1].items()
            return {name: tf.cast(pixels, info.dtype)}
        return {"pixels": pixels}

    inputs = {}
    for key in spec.get("inputs", batch[0].inputs):
        values = [c.inputs[key] for c in batch]
        if key == "pixels":
            tensor = torch.stack(
                [
                    x
                    if torch.is_tensor(x)
                    else torch.from_numpy(np.ascontiguousarray(x))
                    for x in values
                ]
            )
        else:
            tensor = torch.cat(values)
        if (
            tensor.is_floating_point()
            and spec.get("fp16_cuda")
            and runtime.device.type == "cuda"
        ):
            tensor = tensor.half()
        inputs[key] = runtime.move_batch(tensor)
    return inputs


@contextmanager
def video_frames(pixels):
    """Expose the temporary JPEG sequence required by directory-based video models."""
    with TemporaryDirectory(prefix="segmentation-video-") as directory:
        for index, image in enumerate(pixels):
            Image.fromarray(image).convert("RGB").save(
                Path(directory) / f"{index:05d}.jpg", quality=95, subsampling=0
            )
        yield directory


# Input decoding is shared by all three lineages and by benchmark converters.


def _manifest_samples(path):
    def read(name, mode):
        file = path.parent / name
        if file.suffix.lower() == ".npy":
            return np.load(file, allow_pickle=False)
        with Image.open(file) as image:
            return image.convert(mode) if mode else np.asarray(image.copy())

    with path.open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            metadata = row.get("metadata", {})
            for field in (
                "text_prompt",
                "boxes_xyxy",
                "axis_order",
                "affine",
                "spacing_zyx",
            ):
                if field in row:
                    metadata[field] = row[field]
            if "prompt_mask" in row:
                metadata["prompt_masks"] = read(row["prompt_mask"], None)
            yield Sample(row["sample_id"], read(row["image"], "RGB"), metadata)


def load_samples(config):
    """Stream decoded samples without reading beyond the requested batch."""
    if "image_dir" in config:
        root = project_path(config["image_dir"])
        for path in list_images(root, config.get("recursive", False)):
            (image,) = load_rgb_images([path])
            yield Sample(sample_id(path, root), image)
    elif "image_archive" in config:
        with ZipFile(project_path(config["image_archive"])) as archive:
            for name in sorted(archive.namelist()):
                if (
                    name.endswith("/")
                    or Path(name).suffix.lower() not in IMAGE_SUFFIXES
                ):
                    continue
                with archive.open(name) as stream, Image.open(stream) as image:
                    rgb = image.convert("RGB")
                yield Sample(sample_id(name, "."), rgb)
    elif "manifest" in config:
        yield from _manifest_samples(project_path(config["manifest"]))
    elif "dataset" in config:
        dataset = ManifestDataset.from_config(config)
        for index in range(len(dataset)):
            yield dataset.load(index)
    else:
        raise ValueError(
            "Expected image_dir, image_archive, manifest or dataset in input"
        )


class ManifestDataset:
    def __init__(self, name, root, splits, protocol=None):
        self.name = name
        self.root = project_path(root) / name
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
            return sample_id(image, ".")
        name = row["sample_id"].split(":", 1)[-1].replace(":", "/")
        if self.name == "ToonOut":
            return sample_id(name, ".")
        return sample_id(f"{name}.json", ".")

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
            tensor, _ = load_validation_tensors(self, index)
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


def validation_tensors(rgb, target, sample_id, size, seed=1, synthetic=False):
    derived = int.from_bytes(
        hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()[:4], "big"
    )
    rng = random.Random(derived)
    numpy_rng = np.random.RandomState(derived)
    generator = torch.Generator(device="cpu").manual_seed(derived)
    if synthetic:
        image = torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy()).permute(
            2, 0, 1
        )
        label = torch.from_numpy(
            np.asarray(target, dtype=np.float32).squeeze().copy()
        ).unsqueeze(0)
    else:
        rgb = np.asarray(rgb, dtype=np.float32)[10:-10, 10:-10] / 255
        mask = np.asarray(target, dtype=np.float32)[10:-10, 10:-10] / 255 > 0.3
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        label = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        combined = torch.cat((image, label))
        height, width = combined.shape[-2:]
        canvas = size + size // 4
        if (height, width) != (canvas, canvas):
            scale = min(canvas / height, canvas / width)
            new_h, new_w = int(height * scale), int(width * scale)
            pad_h, pad_w = canvas - new_h, canvas - new_w
            combined = transforms.resize(combined, [new_h, new_w])
            combined = transforms.pad(
                combined,
                [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2],
            )
        rotated = transforms.rotate(
            combined,
            rng.uniform(-90, 90),
            interpolation=InterpolationMode.BILINEAR,
            fill=[0] * 4,
        )
        top = numpy_rng.randint(0, canvas - size)
        left = numpy_rng.randint(0, canvas - size)
        cropped = rotated[:, top : top + size, left : left + size]
        image, label = cropped[:-1], cropped[-1:]

    low_definition = False
    if rng.randint(0, 1) == 0:
        brightness = rng.choice([rng.uniform(0.4, 0.5), rng.uniform(1, 1.2)])
        contrast = rng.choice([rng.uniform(0.4, 0.5), rng.uniform(1, 1.5)])
        image = transforms.adjust_brightness(image, brightness)
        image = transforms.adjust_contrast(image, contrast)
        low_definition = brightness <= 0.5 and contrast <= 0.5
    if rng.randint(0, 1) == 0 and not low_definition:
        noise = torch.normal(0.0, 0.05, image.shape, generator=generator)
        image = (image + noise).clamp(0, 1)
    return image.contiguous(), (label[0].numpy() >= 0.5).astype(np.uint8)


def load_validation_tensors(dataset, index):
    """Decode a frozen validation sample and apply its deterministic given-seed augmentation."""
    row = dataset.rows[index]
    assets = dataset.assets(index)
    sample_id = row["sample_id"]
    size = dataset.protocol.get("input_size", 640)
    seed = dataset.protocol.get("seed", 1)
    if assets["image_and_mask_float32"]:
        with np.load(
            dataset.root / assets["image_and_mask_float32"][0]["path"]
        ) as data:
            return validation_tensors(
                data["image"], data["mask"], sample_id, size, seed, synthetic=True
            )

    image_path = dataset.root / assets["image"][0]["path"]
    mask_path = dataset.root / assets["mask"][0]["path"]
    pixels = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    target = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if pixels is None or target is None:
        raise RuntimeError(f"Could not decode AnimeSeg pair: {image_path}, {mask_path}")
    return validation_tensors(
        cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), target, sample_id, size, seed
    )
