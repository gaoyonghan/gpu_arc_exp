from src.lineages.mask_generation.prompted_image_segmentation.components.preprocessors import (
    PromptedImagePreprocessor,
)
from src.lineages.mask_generation.text_guided_segmentation.components.preprocessors import (
    TextGuidedPreprocessor,
)
from src.lineages.mask_generation.video_object_segmentation.components.preprocessors import (
    VideoObjectPreprocessor,
)

PREPROCESSORS = {
    "prompted_image_preprocessor": PromptedImagePreprocessor,
    "text_guided_preprocessor": TextGuidedPreprocessor,
    "video_object_preprocessor": VideoObjectPreprocessor,
}
