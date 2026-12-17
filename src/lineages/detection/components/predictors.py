"""Native model calls. Output selection and decoding belong to postprocessing."""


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
