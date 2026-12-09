"""One call in, native result out. The caller owns batching and inference_context."""


def forward(model, *args, **kwargs):
    return model(*args, **kwargs)


def run_graph(session, feeds, *, output_names=None):
    return session.run(output_names, feeds)


def forward_first(model, inputs):
    return forward(model, inputs)[0]


OPERATIONS = {fn.__name__: fn for fn in (forward, run_graph, forward_first)}


def graph_tensor_output(run, session, inputs):
    """Convert the graph's single native array into the detector tensor contract."""
    import torch
    raw, = run(session, inputs)
    return torch.from_numpy(raw)
