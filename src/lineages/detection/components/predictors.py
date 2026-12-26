"""Native model calls. Output selection and decoding belong to postprocessing."""


from importlib import import_module


def template_forward(model, inputs):
    torch = import_module('torch')
    if isinstance(model, torch.nn.DataParallel):
        raise ValueError('Template features are shared across a batch; use one device per inference process')
    feature_map, _ = model.image_embedder(inputs['pixel_values'])
    features = feature_map.flatten(1, 2)
    total = None
    for query in inputs['template_queries']:
        logits, _ = model.class_predictor(features, query[None].expand(features.shape[0], -1, -1), query_mask=None)
        total = logits.float() if total is None else total + logits.float()
    return dict(logits=total / len(inputs['template_queries']), pred_boxes=model.box_predictor(features, feature_map))


def forward(model, inputs, input_mode='kwargs'):
    if input_mode == 'kwargs':
        return model(**inputs)
    if input_mode == 'single':
        return model(inputs)
    raise ValueError(f'Unsupported forward input mode: {input_mode}')


def generate(model, inputs, max_new_tokens, do_sample=False):
    return model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample)


def run_graph(session, inputs, output_names=None):
    names = output_names or [item.name for item in session.get_outputs()]
    return dict(zip(names, session.run(names, inputs), strict=True))
