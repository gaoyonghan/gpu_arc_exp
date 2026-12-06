"""YOLO pixel geometry and box decoding for released Ultralytics detection heads."""
import numpy as np
import torch

from ...components import postprocessors as post, preprocessors as pre


def prepare_images(images, model, recipe):
    sizes = [(im.height, im.width) for im in images]
    side = recipe['size']
    stride = int(model.stride)
    rect = recipe['geometry'] in ('validation_rect', 'validation_square')
    canvas = pre.rect_batch_hw(sizes, side, stride, 0.5) if recipe['geometry'] == 'validation_rect' else (side, side)
    if recipe['geometry'] == 'autoshape':
        canvas = pre.autoshape_batch_hw(sizes, side, stride)
    auto = not rect and recipe['auto_stride'] and len(set(sizes)) == 1
    frames, transforms = [], []
    for image, (h, w) in zip(images, sizes, strict=True):
        pixels = np.asarray(image)
        if rect and side != max(h, w):
            hw = pre.resize_hw((h, w), canvas=(side, side), rounding='ceil')
            interpolation = recipe['downsample'] if side < max(h, w) else 'bilinear'
            pixels = pre.resize(pixels, hw, backend='cv2', interpolation=interpolation)
        pixels, geom = pre.letterbox(pixels, canvas, auto=auto, stride=stride, scaleup=not rect)
        if rect:
            gain = geom.original_hw[0] / h
            pad = geom.pad_ltrb[:2]
        else:
            ch, cw = geom.canvas_hw
            gain = min(ch / h, cw / w)
            pad = ((cw - w * gain) / 2, (ch - h * gain) / 2)
            if recipe['round_inverse_pad']:
                pad = tuple(round(v - 0.1) for v in pad)
        transforms.append(((h, w), gain, pad))
        frames.append(pre.layout(pixels))
    dtype = torch.float16 if model.fp16 else torch.float32
    return pre.rescale(pre.stack(frames, dtype=dtype, device=model.device), None, divisor=255), transforms


def decode_boxes(output, geometry, threshold, recipe):
    head = recipe['head']
    if head == 'one_to_one' and isinstance(output, dict):
        output = output['one2one']
    prototypes = None
    if head == 'mask_scores':
        output, auxiliary = output
        if isinstance(output, (tuple, list)):
            output, prototypes = output
        else:
            prototypes = auxiliary[-1] if isinstance(auxiliary, (tuple, list)) else auxiliary
    if isinstance(output, (tuple, list)):
        output = output[0]
    if head == 'one_to_one' and output.shape[-1] != 6:
        # The installed YOLOv10 head can return raw per-class scores or decoded boxes.
        from ultralytics.utils.ops import v10postprocess
        candidates = output.transpose(-1, -2)
        boxes, scores, labels = v10postprocess(candidates, recipe['max_det'], candidates.shape[-1] - 4)
        boxes = post.convert_boxes(boxes, source='cxcywh', target='xyxy')
        output = torch.cat((boxes, scores.unsqueeze(-1), labels.unsqueeze(-1)), dim=-1)
    results = []
    for image_index, (rows, (hw, gain, pad)) in enumerate(zip(output, geometry, strict=True)):
        if head in ('end_to_end', 'one_to_one'):
            if recipe.get('filter_by_score', True):
                rows = rows[rows[:, 4] > threshold]
            rows = rows[:recipe['max_det']]
            boxes, scores, labels = rows[:, :4], rows[:, 4], rows[:, 5]
        else:
            if head == 'objectness':
                rows = rows[rows[:, 4] > threshold]
                class_scores = post.combine_objectness(rows[:, 5:], rows[:, 4:5])
            else:
                rows = rows.T
                end = rows.shape[1] - prototypes.shape[1] if prototypes is not None else rows.shape[1]
                class_scores = rows[:, 4:end]
            scores, idx, labels = post.positive_candidates(class_scores, threshold, multi_label=recipe['multi_label'])
            boxes = post.convert_boxes(rows[idx, :4], source='cxcywh', target='xyxy')
            # Preserve the head dtype for corner conversion, then use FP32 for NMS.
            boxes, scores = boxes.float(), scores.float()
            if len(scores) > 30000:
                keep = scores.argsort(descending=True)[:30000]
                boxes, scores, labels, idx = boxes[keep], scores[keep], labels[keep], idx[keep]
            keep = post.class_nms(boxes, scores, labels, recipe['iou'], max_wh=7680)[:recipe['max_det']]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        boxes = post.clip_xyxy(post.undo_letterbox(boxes, gain, pad), hw)
        if prototypes is not None and len(boxes):
            from ultralytics.utils.ops import crop_mask, scale_masks

            logits = post.project_masks(rows[idx[keep], end:], prototypes[image_index])
            masks = post.native_mask_geometry(logits, boxes, hw, scale_masks=scale_masks, crop_masks=crop_mask)
            valid = post.nonempty_mask(masks)
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        if recipe.get('integer_coordinates', False):
            boxes = boxes.round()
        if recipe['round_export']:
            boxes, scores = post.round_export(boxes, scores)
        else:
            boxes, scores = boxes.tolist(), scores.tolist()
        results.append(post.detection_rows(boxes, scores, labels.tolist()))
    return results
