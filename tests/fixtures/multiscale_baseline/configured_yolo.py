"""YOLO pixel geometry and box decoding for released Ultralytics detection heads."""
import numpy as np
import torch

from .registry import bind_slots


def bind_image_operations(recipe):
    slots = {'letterbox': (2, ('auto', 'stride')), 'layout': (1, ()),
             'stack': (1, ('dtype', 'device')), 'rescale': (1, ())}
    if recipe['geometry'] in ('validation_rect', 'autoshape'):
        slots['canvas'] = (3, ())
    if recipe['geometry'] in ('validation_rect', 'validation_square'):
        slots.update(resize_hw=(1, ('canvas',)), downsample=(2, ()), upsample=(2, ()))
    return bind_slots('preprocess', recipe['operations'], slots)


def prepare_images(images, model, recipe, operations):
    sizes = [(im.height, im.width) for im in images]
    side = recipe['size']
    stride = int(model.stride)
    rect = recipe['geometry'] in ('validation_rect', 'validation_square')
    canvas = operations['canvas'](sizes, side, stride) if recipe['geometry'] == 'validation_rect' else (side, side)
    if recipe['geometry'] == 'autoshape':
        canvas = operations['canvas'](sizes, side, stride)
    auto = not rect and recipe['auto_stride'] and len(set(sizes)) == 1
    frames, transforms = [], []
    for image, (h, w) in zip(images, sizes, strict=True):
        pixels = np.asarray(image)
        if rect and side != max(h, w):
            hw = operations['resize_hw']((h, w), canvas=(side, side))
            resize = operations['downsample' if side < max(h, w) else 'upsample']
            pixels = resize(pixels, hw)
        pixels, geom = operations['letterbox'](pixels, canvas, auto=auto, stride=stride)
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
        frames.append(operations['layout'](pixels))
    dtype = torch.float16 if model.fp16 else torch.float32
    return operations['rescale'](operations['stack'](frames, dtype=dtype, device=model.device)), transforms


def bind_box_operations(recipe):
    head = recipe['head']
    slots = {'restore': (3, ()), 'clip': (2, ()), 'format': (3, ())}
    if head == 'one_to_one':
        slots['convert'] = (1, ())
    if head in ('end_to_end', 'one_to_one'):
        if recipe.get('filter_by_score', True):
            slots['filter'] = (2, ())
    else:
        slots.update(select=(2, ()), convert=(1, ()), nms=(3, ()))
        if head == 'objectness':
            slots.update(combine=(2, ()), filter=(2, ()))
        if head == 'mask_scores':
            slots.update(project_masks=(2, ()), mask_geometry=(3, ('scale_masks', 'crop_masks')),
                         mask_valid=(1, ()))
    if recipe['round_export']:
        slots['round'] = (2, ())
    return bind_slots('postprocess', recipe['operations'], slots)


def decode_boxes(output, geometry, threshold, recipe, operations):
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
        boxes = operations['convert'](boxes)
        output = torch.cat((boxes, scores.unsqueeze(-1), labels.unsqueeze(-1)), dim=-1)
    results = []
    for image_index, (rows, (hw, gain, pad)) in enumerate(zip(output, geometry, strict=True)):
        if head in ('end_to_end', 'one_to_one'):
            if recipe.get('filter_by_score', True):
                rows = rows[operations['filter'](rows[:, 4], threshold)]
            rows = rows[:recipe['max_det']]
            boxes, scores, labels = rows[:, :4], rows[:, 4], rows[:, 5]
        else:
            if head == 'objectness':
                rows = rows[operations['filter'](rows[:, 4], threshold)]
                class_scores = operations['combine'](rows[:, 5:], rows[:, 4:5])
            else:
                rows = rows.T
                end = rows.shape[1] - prototypes.shape[1] if prototypes is not None else rows.shape[1]
                class_scores = rows[:, 4:end]
            scores, idx, labels = operations['select'](class_scores, threshold)
            boxes = operations['convert'](rows[idx, :4])
            # Preserve the head dtype for corner conversion, then use FP32 for NMS.
            boxes, scores = boxes.float(), scores.float()
            if len(scores) > 30000:
                keep = scores.argsort(descending=True)[:30000]
                boxes, scores, labels, idx = boxes[keep], scores[keep], labels[keep], idx[keep]
            keep = operations['nms'](boxes, scores, labels)[:recipe['max_det']]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        boxes = operations['clip'](operations['restore'](boxes, gain, pad), hw)
        if prototypes is not None and len(boxes):
            from ultralytics.utils.ops import crop_mask, scale_masks

            logits = operations['project_masks'](rows[idx[keep], end:], prototypes[image_index])
            masks = operations['mask_geometry'](logits, boxes, hw, scale_masks=scale_masks, crop_masks=crop_mask)
            valid = operations['mask_valid'](masks)
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        if recipe.get('integer_coordinates', False):
            boxes = boxes.round()
        if recipe['round_export']:
            boxes, scores = operations['round'](boxes, scores)
        else:
            boxes, scores = boxes.tolist(), scores.tolist()
        results.append(operations['format'](boxes, scores, labels.tolist()))
    return results
