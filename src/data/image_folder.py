from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(image_dir, recursive=False):
    image_dir = Path(image_dir)
    paths = image_dir.rglob("*") if recursive else image_dir.iterdir()
    return sorted(
        path for path in paths
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def load_rgb_images(paths, alpha_background=None):
    images = []
    for path in paths:
        with Image.open(path) as image:
            if alpha_background is not None and ("A" in image.getbands() or "transparency" in image.info):
                background = Image.new("RGB", image.size, tuple(alpha_background))
                rgba = image.convert("RGBA")
                background.paste(rgba, mask=rgba.getchannel("A"))
                images.append(background)
            else:
                images.append(image.convert("RGB"))
    return images


def sample_id(path, image_root):
    return Path(path).relative_to(image_root).with_suffix("").as_posix()
