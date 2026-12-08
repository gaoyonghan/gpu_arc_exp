from src.lineages.mask_generation.prompted_image_segmentation.components.loaders import (
    PromptedImageLoader,
)
from src.lineages.mask_generation.text_guided_segmentation.components.loaders import (
    TextGuidedLoader,
)
from src.lineages.mask_generation.video_object_segmentation.components.loaders import (
    VideoObjectLoader,
)

LOADERS = {
    "prompted_image_loader": PromptedImageLoader,
    "text_guided_loader": TextGuidedLoader,
    "video_object_loader": VideoObjectLoader,
}
