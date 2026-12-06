from ..text_support import TextDetectorBase, format_rows
from . import operations as ops


class SharedImageTemplateBoxes(TextDetectorBase):
    def __init__(self, record, model_path, backend):
        super().__init__(record, model_path, backend)
        self.queries = ops.prepare_owl_queries(self.processor, self.model, self.categories, self.device)

    def predict_batch(self, images, threshold):
        sizes = [{'width': im.width, 'height': im.height, 'id': i} for i, im in enumerate(images)]
        rows = ops.infer_owl_batch(self.processor, self.model, self.queries, images, sizes,
                                   self.ids, self.dtype, self.device, self.limit)
        return format_rows(rows, threshold)
