from src.lineages.mask_generation.prompted_image_segmentation.components.predictors import (
    PromptedImagePredictor,
)
from src.lineages.mask_generation.text_guided_segmentation.components.predictors import (
    TextGuidedPredictor,
)
from src.lineages.mask_generation.video_object_segmentation.components.predictors import (
    VideoObjectPredictor,
)

PREDICTORS = {
    "prompted_image_predictor": PromptedImagePredictor,
    "text_guided_predictor": TextGuidedPredictor,
    "video_object_predictor": VideoObjectPredictor,
}
