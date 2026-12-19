from importlib import import_module


EVALUATORS = {
    "mask-generation": import_module("src.evaluation.mask-generation.evaluator").evaluate,
}
