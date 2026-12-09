from src.evaluation.classification.evaluator import evaluate as evaluate_classification
from src.evaluation.detection.evaluator import evaluate as evaluate_detection


EVALUATORS = {
    "classification": evaluate_classification,
    "detection": evaluate_detection,
}
