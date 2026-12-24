"""Output adapters yield one set of aligned candidate columns per image."""
from importlib import import_module
import numpy as np

from ..contracts import bind


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().float().cpu().numpy()
    value = np.asarray(value)
    return value.astype(np.float32) if value.dtype == np.float16 else value


def tensor_query_outputs(raw, batch, bundle, scores, boxes):
    """Leave query scores and boxes on their device until the configured selection step."""
    for logits, candidates in zip(raw[scores], raw[boxes], strict=True):
        yield dict(scores=logits.float(), boxes=candidates)


def project_channels(data, context, matrix):
    scores = data['scores']
    weights = context['batch_context'][matrix].to(scores.device)
    data['scores'] = scores @ weights.T


def tensor_topk_pairs(data, context, k, sorted=True):
    """Select query/class pairs on-device and copy only selected rows to the export pipeline."""
    scores = data['scores']
    values, flat = scores.flatten().topk(min(k, scores.numel()), sorted=sorted)
    queries = flat // scores.shape[-1]
    data.update(scores=values.cpu().numpy(), boxes=data['boxes'][queries].float().cpu().numpy(),
                labels=(flat % scores.shape[-1]).cpu().numpy(), indices=queries.cpu().numpy())


def unpad_square_boxes(data, context, epsilon):
    h, w = context['geometry']['original_hw']
    fractions = np.array([w, h, w, h], dtype=np.float32) / max(h, w)
    # Scenic corrects center and extent before corner conversion; export coordinates in double precision.
    data['boxes'] = np.clip(data['boxes'] / (fractions + epsilon), 0, 1).astype(np.float64)


def column_outputs(raw, batch, bundle, boxes, scores, labels):
    for box, score, label in zip(raw[boxes], raw[scores], raw[labels], strict=True):
        yield dict(boxes=_array(box), scores=_array(score), labels=_array(label), indices=np.arange(len(box)))


def anchor_outputs(raw, batch, bundle, offsets, scores):
    for delta, logits in zip(raw[offsets], raw[scores], strict=True):
        yield dict(boxes=delta[:, :4].copy(), scores=logits, indices=np.arange(len(delta)))


def add_anchor_centers(data, context):
    h, w = context['geometry']['input_hw']
    anchors = context['bundle'].assets['anchors'][data['indices'], :2]
    data['boxes'][:, :2] += anchors * np.asarray([w, h], dtype=np.float32)


def query_outputs(raw, batch, bundle, scores, boxes, order_logits=None):
    for i, (box, score) in enumerate(zip(_array(raw[boxes]), _array(raw[scores]), strict=True)):
        data = dict(boxes=box, scores=score, indices=np.arange(len(box)))
        if order_logits:
            data['order_logits'] = _array(raw[order_logits][i])
        yield data


def dense_outputs(raw, batch, bundle, layout, index=None, end_to_end=False, objectness=False, class_count=None,
                  mask_coefficients=False):
    if index is not None:
        path = index if isinstance(index, list) else [index]
        for key in path:
            if not isinstance(raw, (tuple, list, dict)):
                raise TypeError(f"Cannot select output path {path!r} from {type(raw).__name__}")
            raw = raw[key]
    if layout not in ('BCN', 'BNC'):
        raise ValueError(f'Unsupported layout: {layout}')
    if class_count == "model":
        class_count = len(bundle.model.names)
    stop = None if class_count is None else 4 + int(class_count)
    for tensor in _array(raw):
        rows = tensor.T if layout == 'BCN' else tensor
        data = dict(boxes=rows[:, :4], indices=np.arange(len(rows)))
        if end_to_end:
            data.update(scores=rows[:, 4], labels=rows[:, 5].astype(int))
        elif objectness:
            score_start = 5
            score_stop = None if class_count is None else score_start + int(class_count)
            data.update(objectness=rows[:, 4:5], scores=rows[:, score_start:score_stop])
        else:
            data['scores'] = rows[:, 4:stop]
            if mask_coefficients:
                data['coefficients'] = rows[:, stop:]
        yield data


def nonempty_masks(data, context, prototype_path):
    torch = import_module("torch")
    process_mask_native = import_module("ultralytics.utils.ops").process_mask_native

    coefficients = data.pop('coefficients')
    if len(coefficients):
        prototypes = context['raw']
        for key in prototype_path:
            prototypes = prototypes[key]
        masks = process_mask_native(prototypes[context['image_index']].float().cpu(),
                                    torch.as_tensor(coefficients), torch.as_tensor(data['boxes']).float(),
                                    context['geometry']['original_hw'])
        _select(data, masks.flatten(1).any(1).numpy().astype(bool))


def spatial_outputs(raw, batch, bundle, fields):
    for values in zip(*(getattr(raw, attr) for attr in fields.values()), strict=True):
        data = {key: _array(value) for key, value in zip(fields, values, strict=True)}
        data['indices'] = np.arange(len(data['boxes']))
        yield data


def generated_text(raw, batch, bundle, prompt_field):
    for ids, inputs, metadata in zip(raw, batch.inputs, batch.auxiliary, strict=True):
        tokens = ids[0, inputs[prompt_field].shape[-1]:]
        if not tokens.numel():
            raise ValueError('No generated tokens')
        yield dict(text=bundle.assets['tokenizer'].decode(tokens).strip(), metadata=metadata)


def region_indices(data, context):
    extract_predictions_to_indexes = import_module(
        "vlm_fo1.mm_utils"
    ).extract_predictions_to_indexes

    metadata = data.pop('metadata')
    pairs = extract_predictions_to_indexes(data.pop('text'))
    indices, names = [], []
    for label, positions in pairs.items():
        for index in sorted(positions):
            if not 0 <= index < len(metadata['bbox_list']):
                raise ValueError(f'Generated region {index} is outside the supplied proposals')
            indices.append(index)
            names.append(label)
    data.update(boxes=np.asarray(metadata['bbox_list'])[indices],
                scores=np.asarray(metadata['score_list'])[indices],
                names=np.asarray(names), indices=np.asarray(indices, dtype=int))


def _sigmoid(values):
    with np.errstate(over='ignore'):
        return 1 / (1 + np.exp(-values))


def activate(data, context, mode):
    scores = data['scores']
    if mode == 'softmax':
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        data['scores'] = exp / exp.sum(axis=-1, keepdims=True)
    elif mode == 'sigmoid':
        data['scores'] = scores.sigmoid() if hasattr(scores, 'sigmoid') else _sigmoid(scores)
    else:
        raise ValueError(f'Unknown activation: {mode}')


def drop_background(data, context):
    data['scores'] = data['scores'][:, :-1]


def combine_objectness(data, context):
    data['scores'] = data['scores'] * data.pop('objectness')


def best_class(data, context):
    data['labels'] = data['scores'].argmax(axis=-1)
    data['scores'] = data['scores'].max(axis=-1)


def _select(data, indices):
    for key in data:
        data[key] = data[key][indices]


def reading_order(data, context):
    probabilities = _sigmoid(data.pop('order_logits'))
    votes = np.triu(probabilities, 1).sum(0) + np.tril(1 - probabilities.T, -1).sum(0)
    data['order'] = np.argsort(np.argsort(votes, kind='stable'))


def sort_by_order(data, context):
    _select(data, np.argsort(data['order'], kind='stable'))


def positive_pairs(data, context, default):
    scores = data['scores']
    candidates, labels = np.nonzero(scores > default)
    _select(data, candidates)
    data.update(labels=labels, scores=scores[candidates, labels])


def topk_pairs(data, context, k):
    scores = data['scores']
    flat = np.argsort(-scores.ravel(), kind='stable')[:k]
    queries, labels = np.unravel_index(flat, scores.shape)
    _select(data, queries)
    data.update(labels=labels, scores=scores[queries, labels])


def threshold(data, context, default, inclusive=False, field='scores'):
    limit = default
    if isinstance(limit, list):
        limit = np.asarray(limit)[data['labels']]
    scores = data[field]
    _select(data, scores >= limit if inclusive else scores > limit)


def cxcywh_to_xyxy(data, context):
    center, extent = np.split(data['boxes'], 2, axis=-1)
    data['boxes'] = np.concatenate((center - extent / 2, center + extent / 2), axis=-1)


def scale_normalized(data, context):
    h, w = context['geometry']['original_hw']
    data['boxes'] *= [w, h, w, h]


def undo_padding(data, context, fractional=False, uniform_height=False):
    geometry = context['geometry']
    sx, sy = geometry['scale']
    left, top, right, bottom = geometry['padding_ltrb']
    if fractional:
        left, top = (left + right) / 2, (top + bottom) / 2
    if uniform_height:
        sx = sy
    boxes = data['boxes'].copy()
    boxes[:, ::2] = (boxes[:, ::2] - left) / sx
    boxes[:, 1::2] = (boxes[:, 1::2] - top) / sy
    data['boxes'] = boxes


def clip(data, context, edges_only=False):
    h, w = context['geometry']['original_hw']
    if edges_only:
        data['boxes'][:, :2] = np.maximum(data['boxes'][:, :2], 0)
        data['boxes'][:, 2:] = np.minimum(data['boxes'][:, 2:], [w, h])
        return
    data['boxes'] = np.clip(data['boxes'], 0, [w, h, w, h])


def valid_boxes(data, context, minimum=0):
    boxes = data['boxes']
    _select(data, ((boxes[:, 2:] - boxes[:, :2]) > minimum).all(axis=1))


def grouped_order(data, context, rules, decimals=2):
    h, w = context['geometry']['original_hw']
    coords = data['boxes'][:, :2] / np.asarray([w, h], dtype=np.float32)
    order = []
    for label in np.unique(data['labels']):
        rows = np.flatnonzero(data['labels'] == label)
        xy = coords[rows]
        xy = np.round(xy - xy.min(axis=0), decimals)
        axes = rules.get(context['model'].names[int(label)], ((1, True), (0, True)))
        keys = [xy[:, axis] if ascending else -xy[:, axis] for axis, ascending in axes]
        order.extend(rows[np.lexsort(keys[::-1])])
    _select(data, np.asarray(order, dtype=int))


def numpy_nms(data, context, iou, agnostic=False):
    """Greedy NMS for graph runtimes without TorchVision, using continuous XYXY coordinates."""
    boxes, labels = data['boxes'], data['labels']
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    order = np.argsort(-data['scores'], kind='stable')
    keep = []
    while order.size:
        current, rest = order[0], order[1:]
        keep.append(current)
        left = np.maximum(boxes[current, :2], boxes[rest, :2])
        right = np.minimum(boxes[current, 2:], boxes[rest, 2:])
        intersection = np.prod(np.maximum(right - left, 0), axis=1)
        union = areas[current] + areas[rest] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        suppress = overlap > iou
        if not agnostic:
            suppress &= labels[current] == labels[rest]
        order = rest[~suppress]
    _select(data, np.asarray(keep, dtype=int))


def nms(data, context, iou, agnostic=False):
    torch = import_module("torch")
    batched_nms = import_module("torchvision.ops").batched_nms

    labels = np.zeros_like(data['labels']) if agnostic else data['labels']
    keep = batched_nms(torch.as_tensor(data['boxes'], dtype=torch.float32),
                       torch.as_tensor(data['scores'], dtype=torch.float32),
                       torch.as_tensor(labels, dtype=torch.long), iou)
    _select(data, keep.numpy())


def topk_candidates(data, context, k):
    confidence = data['scores'].max(axis=-1)
    _select(data, np.argsort(-confidence, kind='stable')[:k])


def topk(data, context, k):
    _select(data, np.argsort(-data['scores'], kind='stable')[:k])


def class_names(data, context, source, names=None):
    model = context['model']
    if source == 'input':
        names = context['input']['texts']
    elif source == 'config':
        names = model.config.id2label
    elif source == 'module':
        names = model.names
    elif source == 'asset':
        names = context['bundle'].assets['labels']
    elif source == 'inline':
        if not names:
            raise ValueError('Inline labels require names')
    else:
        raise ValueError(f'Unknown label source: {source}')
    data['names'] = np.asarray([names[int(label)] for label in data['labels']])


def exclude_labels(data, context, names):
    """Drop explicitly reserved class names while preserving candidate order."""
    _select(data, ~np.isin(data['names'], names))


def detection_rows(data, context):
    rows = []
    for i, (box, score, index) in enumerate(zip(data['boxes'], data['scores'], data['indices'], strict=True)):
        row = dict(bbox_xyxy=box.tolist(), score=float(score), candidate_index=int(index))
        if 'labels' in data:
            row['category_id'] = int(data['labels'][i])
        if 'names' in data:
            row['category_name'] = str(data['names'][i])
        if 'boxes3d' in data:
            row['bbox_3d'] = data['boxes3d'][i].tolist()
        if 'order' in data:
            row['reading_order'] = int(data['order'][i])
        for field in ('scores_2d', 'scores_3d'):
            if field in data:
                row[field] = float(data[field][i])
        rows.append(row)
    return rows


OPERATIONS = {fn.__name__: fn for fn in (
    project_channels, tensor_topk_pairs, unpad_square_boxes, region_indices, activate, drop_background, combine_objectness, best_class, topk_pairs,
    positive_pairs, reading_order, sort_by_order, valid_boxes, grouped_order, nonempty_masks, add_anchor_centers,
    threshold, cxcywh_to_xyxy, scale_normalized, undo_padding, clip, nms, numpy_nms, topk_candidates, topk, class_names, exclude_labels,
)}


def build_postprocessor(steps, outputs):
    extract = bind(outputs, steps[0], None, None, None)
    operations = [bind(OPERATIONS, step, None, None) for step in steps[1:-1]]
    export = bind({'detection_rows': detection_rows}, steps[-1], None, None)

    def process(raw, batch, input_config, bundle):
        results = []
        for i, (data, geometry) in enumerate(zip(extract(raw, batch, bundle), batch.geometry, strict=True)):
            context = dict(geometry=geometry, input=input_config, model=bundle.model, bundle=bundle,
                           raw=raw, image_index=i, batch_context=batch.context)
            for operation in operations:
                operation(data, context)
            results.append(export(data, context))
        return results

    return process
