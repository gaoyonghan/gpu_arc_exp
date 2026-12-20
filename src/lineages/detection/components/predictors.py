"""One call in, native result out. The caller owns batching and inference_context."""


from ..forward_timing import measure_forward


def forward(model, *args, **kwargs):
    with measure_forward():
        return model(*args, **kwargs)


def run_graph(session, feeds, *, output_names=None):
    with measure_forward():
        return session.run(output_names, feeds)


def forward_first(model, inputs):
    return forward(model, inputs)[0]


OPERATIONS = {fn.__name__: fn for fn in (forward, run_graph, forward_first)}


def graph_tensor_output(run, session, inputs):
    """Convert the graph's single native array into the detector tensor contract."""
    import torch
    raw, = run(session, inputs)
    return torch.from_numpy(raw)
