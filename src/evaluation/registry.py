from src.evaluation.classification.evaluator import evaluate


def evaluate_depth_estimation(config):
    from src.evaluation.depth_estimation.evaluator import evaluate as score

    return score(config)


EVALUATORS = {
    "classification": evaluate,
    "depth_estimation": evaluate_depth_estimation,
}
