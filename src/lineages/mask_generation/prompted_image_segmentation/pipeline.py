from src.lineages.mask_generation.pipeline import MaskGenerationLineage


class PromptedImageSegmentationLineage(MaskGenerationLineage):
    """Mask model family dispatched through the shared component pipeline."""

