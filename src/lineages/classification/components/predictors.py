from contextlib import nullcontext

import torch


def forward(model, inputs, runtime, *, input_field=None, autocast_dtype=None, input_dtype=None, constant_ids=None):
    context = (torch.autocast(runtime.device.type, dtype=getattr(torch, autocast_dtype))
               if autocast_dtype else nullcontext())
    with context:
        if input_dtype:
            inputs = inputs.to(getattr(torch, input_dtype))
        if constant_ids:
            args = {name: torch.as_tensor(ids, device=inputs.device, dtype=torch.long)
                    .unsqueeze(0).expand(len(inputs), -1) for name, ids in constant_ids.items()}
            return model(**{input_field: inputs}, **args)
        return model(**{input_field: inputs}) if input_field else model(inputs)


def encoded_features(model, branch, batch):
    """Call one public embedding interface, preserving required masks and spatial data."""
    if 'steps' in branch:
        for step in branch['steps']:
            batch = encoded_features(model, step, batch)
        return batch
    if 'module' in branch:
        model = model.get_submodule(branch['module'])
    method = branch['method']
    if method == 'run_graph':
        session = model[branch['input']]
        feed = batch if isinstance(batch, dict) else {branch['input_field']: batch}
        arrays = {name: value.detach().cpu().numpy() for name, value in feed.items()}
        result, = session.run([branch['feature_field']], arrays)
        return torch.from_numpy(result)
    if method not in ('forward', 'get_image_features', 'get_text_features',
                      'get_image_box_roi_features', 'encode_image', 'encode_text'):
        raise ValueError(f'Unsupported embedding method: {method}')
    encode = getattr(model, method)
    kwargs = branch.get('kwargs', {})
    if isinstance(batch, dict) and 'argument_names' in branch:
        batch = {branch['argument_names'].get(k, k): v for k, v in batch.items()}
    if isinstance(batch, dict) and branch.get('positional'):
        (batch,) = batch.values()
    if isinstance(batch, dict):
        arguments = {k: v for k, v in batch.items() if k != 'pooling_mask'}
        features = encode(**arguments, **kwargs)
    else:
        if 'input_dtype' in branch:
            batch = batch.to(getattr(torch, branch['input_dtype']))
        precision = branch.get('autocast_dtype')
        context = torch.autocast(batch.device.type, dtype=getattr(torch, precision)) if precision else nullcontext()
        with context:
            features = encode(batch, **kwargs)
    if 'feature_field' in branch:
        field = branch['feature_field']
        features = features[field] if isinstance(features, dict) else getattr(features, field)
    if 'layer_index' in branch:
        features = features[branch['layer_index']]
    if 'pooling' in branch:
        mask = batch.get('pooling_mask', batch['attention_mask'])
        if branch['pooling'] == 'masked_mean':
            if not mask.any(dim=1).all():
                raise ValueError('Cannot pool an empty token sequence')
            return torch.stack([row[valid.bool()].mean(0) for row, valid in zip(features, mask, strict=True)])
        if branch['pooling'] != 'last_valid':
            raise ValueError(f"Unsupported pooling: {branch['pooling']}")
        positions = torch.arange(mask.size(1), device=mask.device)
        last = positions.masked_fill(~mask.bool(), -1).amax(dim=1)
        if (last < 0).any():
            raise ValueError('Cannot pool an empty token sequence')
        return features[torch.arange(len(last), device=last.device), last]
    if 'token_index' in branch:
        features = features[:, branch['token_index']]
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    return features


def pool_templates(features, templates):
    unit = torch.nn.functional.normalize(features.float(), dim=-1)
    if templates == 1:
        return unit
    pooled = unit.unflatten(0, (-1, templates)).mean(dim=1)
    return torch.nn.functional.normalize(pooled, dim=-1)


def cosine_similarity(encoder, image, prototypes, *, scale=1.0, bias=None, inverse_scale=False):
    """Dot products against unit class vectors; apply the checkpoint's score calibration."""
    scores = torch.nn.functional.normalize(image.float(), dim=-1) @ prototypes.T
    if isinstance(scale, str):
        value = getattr(encoder, scale).float()
        scale = value.reciprocal() if inverse_scale else value.exp()
    elif inverse_scale:
        scale = 1.0 / scale
    if isinstance(bias, str):
        bias = getattr(encoder, bias).float()
    scores = scores * scale
    return scores if bias is None else scores + bias
