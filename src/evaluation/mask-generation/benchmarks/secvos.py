"""Initialize each SeCVOS object at its first annotated frame."""
import shutil

import numpy as np
from PIL import Image

from .common import video_request, video_target


def samples(data, output, spec, frames):
    for video in (data / "video_id.txt").read_text().split():
        request, names, initial = video_request(output, data / "JPEGImages", video, frames)
        selected = set(names)
        score = {}
        targets = []
        for directory in sorted((data / "Annotations" / video).iterdir()):
            if not directory.is_dir():
                continue
            available = sorted(p for p in directory.glob("*.png") if p.stem in selected)
            if len(available) < 3:
                continue
            obj = directory.name
            (initial / obj).mkdir()
            shutil.copy2(available[0], initial / obj / available[0].name)
            score[obj] = [p.stem for p in available[1:-1]]
            for path in available[1:-1]:
                with Image.open(path) as image:
                    mask = np.asarray(image) > 0
                targets.append(video_target(video, obj, path.stem, mask))
        request["score_frames_by_object"] = score
        request["object_ids"] = list(score)
        yield request, targets


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("SeCVOS")
