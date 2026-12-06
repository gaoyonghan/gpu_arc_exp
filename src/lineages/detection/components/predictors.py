"""One call in, native result out. The caller owns batching and inference_context."""


def forward(model, *args, **kwargs):
    return model(*args, **kwargs)


def run_graph(session, feeds, *, output_names=None):
    return session.run(output_names, feeds)


OPERATIONS = {'forward': forward, 'run_graph': run_graph}
