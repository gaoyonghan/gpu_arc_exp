import numpy as np


def count_pixels(prediction, target, valid, class_count):
    """Count ground truth and predictions only at valid target pixels."""
    shape = (class_count, class_count)
    indices = np.ravel_multi_index((target[valid], prediction[valid]), shape)
    return np.bincount(indices, minlength=class_count**2).reshape(shape)


def pixel_iou(confusion, foreground_id=None):
    """Return the foreground IoU or the mean over classes with nonempty unions."""
    intersection = np.diag(confusion)
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - intersection
    per_class = {
        index: float(matched / total) if total else None
        for index, (matched, total) in enumerate(zip(intersection, union, strict=True))
    }
    if foreground_id is not None:
        return {"IoU": per_class[foreground_id]}, per_class
    values = [value for value in per_class.values() if value is not None]
    return {"mIoU": sum(values) / len(values) if values else None}, per_class
