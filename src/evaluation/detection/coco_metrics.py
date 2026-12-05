from collections import defaultdict
from contextlib import redirect_stdout
import os


def ap_metrics(ground_truth, detections):
    """Project COCO AP, using the same COCOeval for dense and sparse datasets."""
    from pycocotools.cocoeval import COCOeval

    if len(ground_truth.imgs) * len(ground_truth.cats) < 1_000_000:
        scoring = COCOeval(ground_truth, detections, 'bbox')
        scoring.evaluate()
        scoring.accumulate()
        scoring.summarize()
        return dict(zip(('AP', 'AP50'), scoring.stats[:2]))

    return _sparse_ap(ground_truth, detections)


def _annotations_by_category(coco):
    grouped = defaultdict(list)
    for annotation in coco.anns.values():
        grouped[annotation['category_id']].append(annotation)
    return grouped


def _one_category(coco, category, images, annotations):
    from pycocotools.coco import COCO

    subset = COCO()
    subset.dataset = {'images': images, 'categories': [coco.cats[category]], 'annotations': annotations}
    subset.createIndex()
    return subset


def _sparse_ap(ground_truth, detections):
    from pycocotools.cocoeval import COCOeval

    # COCO averages valid precisions across categories. Empty pairs of image and
    # category produce None in evaluateImg, so they can be omitted before scoring.
    sums = {'AP': 0.0, 'AP50': 0.0}
    counts = dict.fromkeys(sums, 0)
    truths = _annotations_by_category(ground_truth)
    predictions = _annotations_by_category(detections)
    with open(os.devnull, 'w') as quiet, redirect_stdout(quiet):
        for category in sorted(ground_truth.cats):
            positive_images = ground_truth.catToImgs.get(category, [])
            if not positive_images:
                continue
            image_ids = sorted(set(positive_images).union(detections.catToImgs.get(category, [])))
            images = [ground_truth.imgs[image_id] for image_id in image_ids]
            truth_subset = _one_category(ground_truth, category, images, truths[category])
            predicted_subset = _one_category(detections, category, images, predictions[category])
            scoring = COCOeval(truth_subset, predicted_subset, 'bbox')
            # For requested AP the area and maxDet slices are 'all' and 100.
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
