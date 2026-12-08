from src.lineages.mask_generation.pipeline import MaskGenerationLineage


class VideoObjectSegmentationLineage(MaskGenerationLineage):
    """Mask model family dispatched through the shared component pipeline."""

