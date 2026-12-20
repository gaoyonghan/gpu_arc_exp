from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
import os
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory


# Use 64-bit fields so spilling scores and coordinates preserves COCO's tie order.
_RECORD = Struct('<qq5d')


def ap_metrics(ground_truth, images, work_dir=None):
    """Score mapped COCO boxes from one image at a time."""
    from pycocotools.cocoeval import COCOeval

    if len(ground_truth.imgs) * len(ground_truth.cats) < 1_000_000:
        boxes = [box for _, rows in images for box in rows]
        scoring = COCOeval(ground_truth, _load_results(ground_truth, boxes), 'bbox')
        scoring.evaluate()
        scoring.accumulate()
        scoring.summarize()
        return dict(zip(('AP', 'AP50'), scoring.stats[:2]))
    with TemporaryDirectory(dir=work_dir) as scratch:
        return _sparse_ap(ground_truth, images, Path(scratch))


def _load_results(truth, boxes):
    from pycocotools.coco import COCO

    if boxes:
        return truth.loadRes(boxes)
    result = COCO()
    result.dataset = {**truth.dataset, 'annotations': []}
    result.createIndex()
    return result


def _write_partitions(images, positive_categories, directory):
    # Keep at most COCO's 100 highest scoring detections per image and category.
    # Stable sorting preserves the original order of equal scores.
    paths = {}
    with ExitStack() as resources:
        handles = {}
        for image_id, rows in images:
            by_category = defaultdict(list)
            for box in rows:
                if box['category_id'] in positive_categories:
                    by_category[box['category_id']].append(box)
            for category, boxes in by_category.items():
                partition = category % 256
                if partition not in handles:
                    paths[partition] = directory / str(partition)
                    handles[partition] = resources.enter_context(paths[partition].open('wb'))
                top = sorted(boxes, key=lambda box: box['score'], reverse=True)[:100]
                handles[partition].write(b''.join(_RECORD.pack(category, image_id, box['score'], *box['bbox']) for box in top))
    return paths


def _read_partition(path):
    categories = defaultdict(list)
    if path is not None:
        with path.open('rb') as source:
            while block := source.read(_RECORD.size * 4096):
                for category, image_id, score, x, y, w, h in _RECORD.iter_unpack(block):
                    categories[category].append({'image_id': image_id, 'category_id': category,
                                                 'score': score, 'bbox': [x, y, w, h]})
    return categories


def _sparse_ap(ground_truth, images, directory):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truths = defaultdict(list)
    for annotation in ground_truth.anns.values():
        truths[annotation['category_id']].append(annotation)
    files = _write_partitions(images, truths, directory)
    sums = {'AP': 0.0, 'AP50': 0.0}
    counts = dict.fromkeys(sums, 0)
    partitions = defaultdict(list)
    for category in sorted(truths):
        partitions[category % 256].append(category)
    with open(os.devnull, 'w') as quiet, redirect_stdout(quiet):
        for partition, categories in partitions.items():
            predictions = _read_partition(files.get(partition))
            for category in categories:
                boxes = predictions.pop(category, [])
                ids = set(ground_truth.catToImgs[category]).union(b['image_id'] for b in boxes)
                truth = COCO()
                truth.dataset = {'images': [ground_truth.imgs[i] for i in sorted(ids)],
                                 'categories': [ground_truth.cats[category]], 'annotations': truths[category]}
                truth.createIndex()
                scoring = COCOeval(truth, _load_results(truth, boxes), 'bbox')
                scoring.params.areaRng = [scoring.params.areaRng[0]]
                scoring.params.areaRngLbl = ['all']
                scoring.params.maxDets = [100]
                scoring.evaluate()
                scoring.accumulate()
                precision = scoring.eval['precision'][:, :, 0, 0, 0]
                for key, values in (('AP', precision), ('AP50', precision[0])):
                    valid = values[values >= 0]
                    sums[key] += valid.sum()
                    counts[key] += valid.size
    return {key: sums[key] / counts[key] if counts[key] else -1.0 for key in sums}
