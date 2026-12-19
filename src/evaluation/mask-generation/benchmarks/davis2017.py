"""Initialize DAVIS objects on the first frame and ignore void pixels."""
import shutil

import numpy as np
from PIL import Image

from .common import encode_mask, video_request, video_target


def samples(data, output, spec, frames):
    root = data / "DAVIS"
    for video in (root / "ImageSets/2017/val.txt").read_text().split():
        request, names, initial = video_request(output, root / "JPEGImages/480p", video, frames)
        annotations = root / "Annotations/480p" / video
        first = annotations / (names[0] + ".png")
        with Image.open(first) as image:
            ids = [int(x) for x in np.unique(np.asarray(image)) if x not in (0, 255)]
        shutil.copy2(first, initial / first.name)
        request["score_frames_by_object"] = {str(obj): names[1:-1] for obj in ids}
        request["object_ids"] = ids
        targets = []
        for obj in ids:
            for frame in names[1:-1]:
                with Image.open(annotations / (frame + ".png")) as image:
                    labels = np.asarray(image)
                row = video_target(video, obj, frame, labels == obj)
                row["valid"] = encode_mask(labels != 255)
                targets.append(row)
        yield request, targets


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("DAVIS-2017")
