"""Detection postprocessing primitives. Tensor operations below work on one image.

Box format, score activation and clipping are explicit choices. Functions never
infer a detector family, reorder candidates implicitly, or consult ground truth.
"""
from collections.abc import Mapping

import numpy as np
from importlib.util import find_spec

# ONNX-only environments execute the NumPy operations without installing PyTorch.
if find_spec("torch") is not None:
    import torch
    from torchvision.ops import batched_nms, box_convert, clip_boxes_to_image, nms


def select_output(output, key):
    """Gather a named field or positional output without processing its value."""
    return output[key] if isinstance(output, Mapping) or isinstance(key, int) else getattr(output, key)


def select_graph_output(values, *, rank, last_dim, equal=True):
    """Match the MX DETR ONNX contract (first matching array in graph order)."""
    return next(v for v in values if v.ndim == rank and (v.shape[-1] == last_dim) == equal)


def activate_scores(logits, *, mode, dim=-1):
    """Transform raw logits exactly once; pass probabilities through unchanged."""
    if mode == 'softmax':
        if isinstance(logits, np.ndarray):
            exp = np.exp(logits - logits.max(axis=dim, keepdims=True))
            return exp / exp.sum(axis=dim, keepdims=True)
        return logits.softmax(dim=dim)
    if mode == 'sigmoid':
        return logits.sigmoid()
    if mode == 'identity':
        return logits
    raise ValueError(f'unknown score activation {mode}')


def drop_background(scores, *, index=-1):
    """Remove a score column; class IDs index the remaining vocabulary."""
    if isinstance(scores, np.ndarray):
        return np.delete(scores, index, axis=-1)
    index = range(scores.shape[-1])[index]
    return torch.cat((scores[..., :index], scores[..., index + 1:]), dim=-1)


def best_per_query(scores):
    """[queries, classes] -> (scores, class indices), one winner per query."""
    if isinstance(scores, np.ndarray):
        return scores.max(axis=-1), scores.argmax(axis=-1)
    return scores.max(dim=-1)


def topk_pairs(scores, k, *, sorted=True, cap_to_available=True):
    """[queries, classes] -> scores, query indices, class indices, allowing repeats."""
    limit = min(k, scores.numel()) if cap_to_available else k
    values, indices = scores.flatten().topk(limit, sorted=sorted)
    return values, indices // scores.shape[-1], indices % scores.shape[-1]


def positive_candidates(scores, threshold, *, multi_label):
    """Strict YOLO score cutoff. Multi-label returns every surviving pair."""
    if multi_label and scores.shape[-1] > 1:
        q, c = (scores > threshold).nonzero(as_tuple=True)
        return scores[q, c], q, c
    values, classes = best_per_query(scores)
    q = (values > threshold).nonzero(as_tuple=True)[0]
    return values[q], q, classes[q]


def combine_objectness(class_probabilities, objectness):
    """Multiply per-box objectness [..., 1] by class probabilities [..., C]."""
    return class_probabilities * objectness


def threshold_mask(scores, threshold, *, inclusive=False):
    return scores >= threshold if inclusive else scores > threshold


def limit_labels(labels, class_count):
    """Mask padded class slots in a positive, zero-based vocabulary."""
    return labels < class_count


def convert_boxes(boxes, *, source, target):
    """Convert box coordinates with torchvision. No scale/clamp is implied."""
    if isinstance(boxes, np.ndarray) and (source, target) == ("cxcywh", "xyxy"):
        center, half = boxes[..., :2], boxes[..., 2:] / 2
        return np.concatenate((center - half, center + half), axis=-1)
    return box_convert(boxes, in_fmt=source, out_fmt=target)


def scale_normalized(boxes, original_hw):
    """Normalized x,y coordinates -> pixels using (height,width)."""
    h, w = original_hw
    scale = (w, h, w, h)
    return boxes * (np.asarray(scale, dtype=boxes.dtype) if isinstance(boxes, np.ndarray) else boxes.new_tensor(scale))


def clip_xyxy(boxes, original_hw):
    return clip_boxes_to_image(boxes, original_hw)


def undo_letterbox(boxes, gain, pad_xy):
    """Reverse the pixel transform with the publisher's gain and exact x/y pad.

    Pass the scalar gain actually consumed by scale_boxes, not two resize ratios.
    Edge clipping is a separate operation.
    """
    return (boxes - boxes.new_tensor((*pad_xy, *pad_xy))) / gain


def unpad_square_cxcywh(boxes, original_hw, *, epsilon=1e-6):
    """Correct a square padded input before corner conversion (Scenic convention)."""
    h, w = original_hw
    fractions = boxes.new_tensor((w,h,w,h)) / max(h,w)
    return (boxes / (fractions + epsilon)).clamp(0, 1)


def class_nms(boxes, scores, labels, iou_threshold, *, agnostic=False, max_wh=None, nms_fn=None):
    """Keep indices via publisher fixed offsets (YOLO) or torchvision batched NMS."""
    if max_wh is None:
        return batched_nms(boxes, scores, labels*0 if agnostic else labels, iou_threshold)
    offsets = labels.to(boxes)[:, None] * (0 if agnostic else max_wh)
    return (nms_fn or nms)(boxes + offsets, scores, iou_threshold)


def tensor_gather(tensor, indices):
    return tensor[indices]


def rank_indices(values, *, descending, stable=True):
    return values.argsort(descending=descending, stable=stable)


def truncate(values, limit):
    return values[:limit]


def mean_template_logits(logits):
    """Sequential float32 addition matches template execution; activate afterwards."""
    total = None
    count = 0
    for element in logits:
        total = element.float() if total is None else total + element.float()
        count += 1
    if not count:
        raise ValueError('at least one template is required')
    return total / count


def project_token_scores(token_probabilities, positive_map):
    return token_probabilities @ positive_map.T


def reading_order_ranks(pair_logits):
    """Pairwise reading-order logits [Q,Q] -> inverse rank per query [Q]."""
    p = pair_logits.sigmoid()
    votes = p.triu(diagonal=1).sum(dim=0) + (1-p.T).tril(diagonal=-1).sum(dim=0)
    order = votes.argsort()
    return torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))


def nonempty_mask(masks):
    """One keep bit per instance, preserving associated detection alignment."""
    return masks.flatten(1).bool().any(dim=1)


def project_masks(coefficients, prototypes):
    """Multiply mask coefficients [N,C] and protos [C,H,W] into mask logits."""
    c,h,w = prototypes.shape
    return (coefficients @ prototypes.float().view(c,-1)).view(-1,h,w)


def native_mask_geometry(mask_logits, boxes_xyxy, original_hw, *, scale_masks, crop_masks):
    """Reuse the installed publisher's native resize/crop primitives (retina mode)."""
    return crop_masks(scale_masks(mask_logits[None], original_hw)[0], boxes_xyxy).gt_(0.0).byte()


def polygons_from_masks(boxes, masks, scale_xy, *, extract):
    """Use publisher polygon geometry on score-filtered, reading-order rows."""
    return extract(boxes.detach().cpu().numpy(), masks.detach().cpu().numpy(), scale_xy)


def minimum_box_size_mask(boxes_xyxy, minimum):
    """Keep boxes whose width and height are strictly above minimum pixels."""
    return ((boxes_xyxy[:, 2:] - boxes_xyxy[:, :2]) > minimum).all(dim=1)


def valid_detections(boxes, scores, *, box_format='xyxy'):
    """One keep bit per detection; OWL validates normalized width/height before decoding."""
    if box_format == 'cxcywh':
        width, height = boxes[:, 2], boxes[:, 3]
    elif box_format == 'xyxy':
        width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    else:
        raise ValueError(f'unknown box format {box_format}')
    return (width > 0) & (height > 0) & scores.isfinite()


def map_labels(labels, vocabulary):
    """Map request-local class IDs (or text keys) through the supplied vocabulary."""
    return [vocabulary[i] for i in labels]


def offset_labels(labels, start):
    return labels + start


def round_export(boxes_xyxy, scores, *, box_decimals=3, score_decimals=5):
    """Publisher's JSON exporter rounds top-left xywh, not corners or tensors.

    Width/height are computed in input precision; Python round is applied only
    after conversion to host values, exactly as with the publisher's JSON writer.
    """
    # The publisher converts to center xywh then subtracts half the width/height.
    boxes = convert_boxes(boxes_xyxy, source='xyxy', target='cxcywh')
    boxes[:, :2] -= boxes[:, 2:] / 2
    rows = []
    for box in boxes.tolist():
        x,y,w,h = (round(float(v), box_decimals) for v in box)
        rows.append([x,y,x+w,y+h])
    return rows, [round(float(s),score_decimals) for s in scores.tolist()]


def detection_rows(boxes, scores, labels):
    """Single-image prediction contract. Preserve order and supplied class IDs."""
    return [{'bbox_xyxy': list(map(float,b)), 'score': float(s), 'class_id': int(c)}
            for b,s,c in zip(boxes,scores,labels,strict=True)]


def max_class_score(scores):
    return scores.amax(dim=-1)


def topk_queries(scores, k):
    return scores.topk(min(k, scores.numel())).indices


def reorder_groups(boxes, labels, names, rules, *, decimals=2):
    """Native grouped reading order, stable on ties. Rules give axis and direction.

    Input host arrays; subtract the minimum within each group before rounding.
    Rule examples: {'column': ((0, True),(1, True))}; default y then x.
    """
    order = []
    for i,name in enumerate(names):
        rows = np.flatnonzero(labels == i)
        if not len(rows):
            continue
        coords = boxes[rows, :2]
        coords = np.round(coords - coords.min(axis=0), decimals)
        rule = rules.get(name, ((1,True),(0,True)))
        keys = [coords[:,axis] if ascending else -coords[:,axis] for axis,ascending in rule]
        order.extend(rows[np.lexsort(keys[::-1])])
    return np.asarray(order, dtype=np.int64)


def index_thresholds(labels, names, thresholds):
    """Read a publisher-provided per-class threshold keyed by display name."""
    return torch.as_tensor([thresholds[names[int(label)]] for label in labels],
                           device=labels.device, dtype=torch.float64)


def transpose_candidates(tensor):
    return tensor.transpose(-1, -2)


OPERATIONS = {f.__name__: f for f in (
    select_output, select_graph_output, activate_scores, drop_background, best_per_query,
    topk_pairs, positive_candidates, combine_objectness, threshold_mask, limit_labels,
    convert_boxes, scale_normalized, clip_xyxy, undo_letterbox, unpad_square_cxcywh,
    class_nms, tensor_gather, rank_indices, truncate, mean_template_logits,
    project_token_scores, reading_order_ranks, nonempty_mask, project_masks,
    native_mask_geometry, polygons_from_masks, valid_detections, map_labels,
    offset_labels, round_export, detection_rows, max_class_score, topk_queries,
    reorder_groups, index_thresholds, transpose_candidates,
)}


# Runtime call contracts for configured multiscale detection postprocessing.
_POSTPROCESS_INPUTS = {
    'restore': 3, 'clip': 2, 'format': 3, 'select': 2, 'nms': 3,
    'convert': 1, 'filter': 2, 'combine': 2, 'round': 2,
    'project_masks': 2, 'mask_geometry': 3, 'mask_valid': 1,
    'rank': 1, 'initial_filter': 1, 'class_filter': 2,
    'request_filter': 2, 'reading_order': 3, 'size_filter': 2, 'thresholds': 3,
}


def _bind_postprocess_operations(config):
    from .registry import bind_operation

    specs = config.get('operations')
    if not isinstance(specs, dict) or not specs:
        raise ValueError('postprocess.operations must be a non-empty object')
    unknown_slots = specs.keys() - _POSTPROCESS_INPUTS.keys()
    if unknown_slots:
        raise ValueError(f'unknown postprocess operation slots: {sorted(unknown_slots)}')
    bound = {}
    for name, spec in specs.items():
        operation_name = spec if isinstance(spec, str) else spec.get('type')
        input_count = _POSTPROCESS_INPUTS[name]
        if name == 'select' and operation_name == 'best_per_query':
            input_count = 1
        runtime = ('scale_masks', 'crop_masks') if name == 'mask_geometry' else ()
        bound[name] = bind_operation(
            'postprocess', spec, inputs=range(input_count), runtime=runtime
        )
    return bound


def _required_operations(operations, required):
    missing = set(required) - operations.keys()
    if missing:
        raise ValueError(f'postprocess.operations missing required slots: {sorted(missing)}')


def _as_detection_output(output, *, head):
    if head == 'one_to_one' and isinstance(output, Mapping):
        output = output['one2one']
    if isinstance(output, (tuple, list)):
        output = output[0]
    return output


def _decode_v10_rows(output, max_det, convert):
    """Decode Ultralytics YOLOv10 raw tensors; decoded six-column rows pass through."""
    if output.shape[-1] == 6:
        return output
    from ultralytics.utils.ops import v10postprocess

    candidates = output.transpose(-1, -2)
    boxes, scores, labels = v10postprocess(candidates, max_det, candidates.shape[-1] - 4)
    boxes = convert(boxes)
    return torch.cat((boxes, scores.unsqueeze(-1), labels.unsqueeze(-1)), dim=-1)


def _decode_ultralytics(output, geometry, threshold, config, operations):
    head = config['head']
    prototypes = None
    if head == 'mask_scores':
        output, auxiliary = output
        if isinstance(output, (tuple, list)):
            output, prototypes = output
        else:
            prototypes = auxiliary[-1] if isinstance(auxiliary, (tuple, list)) else auxiliary
    output = _as_detection_output(output, head=head)
    if head == 'one_to_one':
        output = _decode_v10_rows(output, config['max_det'], operations['convert'])

    results = []
    for image_index, (rows, (hw, gain, pad)) in enumerate(zip(output, geometry, strict=True)):
        if head in ('end_to_end', 'one_to_one'):
            if config.get('filter_by_score', True):
                rows = rows[operations['filter'](rows[:, 4], threshold)]
            rows = rows[:config['max_det']]
            boxes, scores, labels = rows[:, :4], rows[:, 4], rows[:, 5]
            candidate_indices = None
            keep = None
            end = None
        else:
            if head == 'objectness':
                rows = rows[operations['filter'](rows[:, 4], threshold)]
                class_scores = operations['combine'](rows[:, 5:], rows[:, 4:5])
            else:
                rows = rows.T
                end = rows.shape[1] - prototypes.shape[1] if prototypes is not None else rows.shape[1]
                class_scores = rows[:, 4:end]
            scores, candidate_indices, labels = operations['select'](class_scores, threshold)
            boxes = operations['convert'](rows[candidate_indices, :4])
            boxes, scores = boxes.float(), scores.float()
            if len(scores) > 30000:
                limit = operations['rank'](scores)[:30000]
                boxes, scores = boxes[limit], scores[limit]
                labels, candidate_indices = labels[limit], candidate_indices[limit]
            keep = operations['nms'](boxes, scores, labels)[:config['max_det']]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        boxes = operations['clip'](operations['restore'](boxes, gain, pad), hw)
        if prototypes is not None and len(boxes):
            from ultralytics.utils.ops import crop_mask, scale_masks

            coefficients = rows[candidate_indices[keep], end:]
            logits = operations['project_masks'](coefficients, prototypes[image_index])
            masks = operations['mask_geometry'](
                logits, boxes, hw, scale_masks=scale_masks, crop_masks=crop_mask
            )
            valid = operations['mask_valid'](masks)
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        if config.get('integer_coordinates', False):
            boxes = boxes.round()
        if config['round_export']:
            boxes, scores = operations['round'](boxes, scores)
        else:
            boxes, scores = boxes.tolist(), scores.tolist()
        results.append(operations['format'](boxes, scores, labels.tolist()))
    return results


def _decode_rectangular(output, geometry, threshold, config, operations):
    predictions = output[0] if isinstance(output, (tuple, list)) else output
    results = []
    for raw, (original, gain, pad) in zip(predictions, geometry, strict=True):
        candidates = raw[operations['filter'](raw[:, 4], threshold)]
        probabilities = operations['combine'](candidates[:, 5:], candidates[:, 4:5])
        scores, ids, labels = operations['select'](probabilities, threshold)
        boxes = operations['convert'](candidates[:, :4])[ids].float()
        scores = scores.float()
        ranked = operations['rank'](scores)[:config['max_candidates']]
        boxes, scores, labels = boxes[ranked], scores[ranked], labels[ranked]
        keep = operations['nms'](boxes, scores, labels)[:config['max_det']]
        boxes = operations['clip'](operations['restore'](boxes[keep], gain, pad), original)
        boxes, scores = operations['round'](boxes, scores[keep])
        results.append(operations['format'](boxes, scores, labels[keep].tolist()))
    return results


def _decode_yolox(output, geometry, threshold, config, labels, operations):
    hw, canvas_hw = geometry
    parameters = config['parameters']
    class_scores, class_ids = operations['select'](output[:, 5:5 + len(labels)])
    scores = operations['combine'](class_scores, output[:, 4])
    keep = operations['initial_filter'](scores)
    boxes = operations['convert'](output[keep, :4])
    scores, class_ids = scores[keep], class_ids[keep]
    selected = operations['nms'](boxes, scores, class_ids)
    scores, class_ids = scores[selected], class_ids[selected]
    gain = (output.new_tensor(canvas_hw) / output.new_tensor(hw)).min()
    boxes = operations['clip'](boxes[selected] / gain, hw)
    keep = operations['size_filter'](boxes, parameters['min_bbox_size'])
    cutoff = parameters[config['score_threshold']]
    if isinstance(cutoff, dict):
        cutoff = operations['thresholds'](class_ids, labels, cutoff)
    keep &= operations['class_filter'](scores, cutoff)
    boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
    if parameters['normalize_boxes']:
        boxes = boxes / output.new_tensor((hw[1], hw[0], hw[1], hw[0]))
    boxes, scores, class_ids = (v.detach().cpu().numpy() for v in (boxes, scores, class_ids))
    if 'reading_order' in operations:
        order = operations['reading_order'](boxes, class_ids, labels)
        boxes, scores, class_ids = boxes[order], scores[order], class_ids[order]
    if parameters['normalize_boxes']:
        boxes *= np.asarray((hw[1], hw[0], hw[1], hw[0]))
    keep = operations['request_filter'](scores, threshold)
    return [operations['format'](boxes[keep], scores[keep], class_ids[keep])]


def build_postprocessor(config, *, labels=None):
    """Bind model-declared operations and return its configured detection decoder.

    ``contract`` describes the native output and geometry data contract. It does
    not select a model implementation; each contract executes the configured
    primitive operations and preserves its native data dependencies.
    """
    contract = config.get('contract')
    operations = _bind_postprocess_operations(config)
    if contract == 'ultralytics_rows':
        head = config.get('head')
        if head not in ('class_scores', 'objectness', 'mask_scores', 'end_to_end', 'one_to_one'):
            raise ValueError(f'unknown Ultralytics output head contract: {head!r}')
        required = {'restore', 'clip', 'format'}
        if head in ('end_to_end', 'one_to_one'):
            if config.get('filter_by_score', True):
                required.add('filter')
            if head == 'one_to_one':
                required.add('convert')
        else:
            required.update(('select', 'convert', 'nms', 'rank'))
            if head == 'objectness':
                required.update(('filter', 'combine'))
            if head == 'mask_scores':
                required.update(('project_masks', 'mask_geometry', 'mask_valid'))
        if config.get('round_export'):
            required.add('round')
        _required_operations(operations, required)
        return lambda output, geometry, threshold: _decode_ultralytics(
            output, geometry, threshold, config, operations
        )
    if contract == 'rectangular_rows':
        _required_operations(operations, {'filter', 'combine', 'select', 'convert', 'rank',
                                          'nms', 'restore', 'clip', 'round', 'format'})
        return lambda output, geometry, threshold: _decode_rectangular(
            output, geometry, threshold, config, operations
        )
    if contract == 'yolox_rows':
        if not labels:
            raise ValueError('yolox_rows requires network labels')
        _required_operations(operations, {'select', 'combine', 'initial_filter', 'convert',
                                          'nms', 'clip', 'class_filter', 'request_filter', 'format'})
        _required_operations(operations, {'size_filter'})
        if isinstance(config['parameters'][config['score_threshold']], dict):
            _required_operations(operations, {'thresholds'})
        if 'reading_order' in config['operations']:
            _required_operations(operations, {'reading_order'})
        return lambda output, geometry, threshold: _decode_yolox(
            output, geometry, threshold, config, labels, operations
        )
    raise ValueError(f'unknown multiscale postprocess contract: {contract!r}')


OPERATIONS.update({
    'select_output': select_output,
    'decode_v10_rows': _decode_v10_rows,
    'minimum_box_size_mask': minimum_box_size_mask,
})
