from .region_ap import score_mask_ap


def score_instances(samples, classes):
    images = []
    annotations = []
    detections = []
    for image_id, (target, prediction) in enumerate(samples, start=1):
        if "shape" in target:
            height, width = target["shape"]
        else:
            height, width = target["height"], target["width"]
        if "shape" in prediction and prediction["shape"] != [height, width]:
            raise ValueError(f"Instance mask dimensions differ for image {image_id}")
        images.append({"id": image_id, "width": width, "height": height})
        for rows, records in (
            (annotations, target["instances"]),
            (detections, prediction["instances"]),
        ):
            rows.extend(
                dict(record, id=number, image_id=image_id)
                for number, record in enumerate(records, start=len(rows) + 1)
            )
    return score_mask_ap(images, classes, annotations, detections)
