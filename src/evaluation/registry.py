from src.evaluation.classification.evaluator import evaluate
from src.evaluation.keypoint_detection.evaluator import evaluate as evaluate_keypoints


EVALUATORS = {"classification": evaluate, "keypoint_detection": evaluate_keypoints}
