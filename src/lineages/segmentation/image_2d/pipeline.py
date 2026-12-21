from PIL import Image

from ..components import predictors, preprocessors
from ..contracts import InferenceContext
from ..pipeline import SegmentationStages


class Image2DLineage(SegmentationStages):
    strategies = {
        "direct": (None, "dpt_rectangular", "signature"),
        "stateful": ("image_prompts",),
    }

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

    def _direct(self, contexts):
        inputs = preprocessors.prepare_batch(
            contexts, self.model, self.forward, self.backend
        )
        return predictors.forward(self.model, inputs, self.forward)

    def predict(self, contexts):
        if self.forward["strategy"] == "stateful":
            for ctx in contexts:
                yield (
                    None
                    if ctx.empty
                    else predictors.image_prompts(
                        self.model, **ctx.inputs, **self.forward["kwargs"]
                    )
                )
            return

        if (
            self.forward.get("batch")
            and len(contexts) > 1
            and not any(c.empty for c in contexts)
        ):
            shapes = [{k: v.shape for k, v in c.inputs.items()} for c in contexts]
            if all(shape == shapes[0] for shape in shapes):
                output = self._direct(contexts)
                for index in range(len(contexts)):
                    part = slice(index, index + 1)
                    if hasattr(output, "logits"):
                        yield {"logits": output.logits[part]}
                    elif isinstance(output, dict):
                        yield {name: value[part] for name, value in output.items()}
                    else:
                        yield output[part]
                return

        for ctx in contexts:
            yield None if ctx.empty else self._direct([ctx])
