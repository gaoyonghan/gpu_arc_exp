from src.evaluation.benchmarks.imagenet1k import ImageNet1KAdapter


BENCHMARKS = {"imagenet1k": ImageNet1KAdapter}


def create_benchmark(name, annotations):
    try:
        adapter_type = BENCHMARKS[name]
    except KeyError as error:
        raise KeyError(f"No ground-truth adapter registered for benchmark: {name}") from error
    return adapter_type(annotations)
