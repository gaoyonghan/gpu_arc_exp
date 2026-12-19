from PIL import Image

from ..contracts import InferenceContext
from ..pipeline import SegmentationStages


class Image2DLineage(SegmentationStages):
    def context(self, sample):
        image = sample.image
        if isinstance(image, Image.Image):
            size = (image.height, image.width)
        elif image.ndim in (2, 3):
            size = (
                image.shape[-2:]
                if sample.metadata.get("axis_order") == "cyx"
                else image.shape[:2]
            )
        else:
            raise ValueError("Expected a 2D image or multiband raster")
        return InferenceContext(sample, size)
