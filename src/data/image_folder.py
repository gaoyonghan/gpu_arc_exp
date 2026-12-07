from PIL import Image


def list_images(root, recursive=False, image_list=None):
    if image_list is not None:
        # Preserve benchmark order and exclude depth PNGs from the RGB input.
        return [
            root / name
            for name in image_list.read_text(encoding="utf-8").splitlines()
            if name
        ]
    paths = root.glob("**/*" if recursive else "*")
    return sorted(
        p
        for p in paths
        if p.is_file() and p.suffix.lower() in {".png", ".jpeg", ".jpg"}
    )


def load_rgb_images(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def sample_id(path, root):
    return path.relative_to(root).as_posix()
