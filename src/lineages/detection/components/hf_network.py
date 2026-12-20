from .loaders import load_configured_network, prepare_module


def load_hf_model(model_path, record, backend):
    model = load_configured_network(model_path, record['network'], record['weights'])
    return prepare_module(model, backend)
