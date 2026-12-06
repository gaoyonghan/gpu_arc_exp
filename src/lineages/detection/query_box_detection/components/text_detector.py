from ...text_support import TextDetectorBase, format_rows
from . import text_operations as ops


class TextBoxDetection(TextDetectorBase):
    def prepare(self, images):
        sizes = [{'width': im.width, 'height': im.height, 'id': i} for i, im in enumerate(images)]
        if self.family == 'grounding_dino':
            caption, spans = ops.build_grounding_caption(self.categories)
            inputs = self.processor(images=images, text=[caption] * len(images), return_tensors='pt')
            context = (sizes, caption, spans)
        else:
            labels = [ops.dino_label(category['name']) for category in self.categories]
            if len(images) == 1:
                text = labels
                inputs = self.processor(images[0], text=text, return_tensors='pt')
            else:
                text = [labels for _ in images]
                inputs = self.processor(images=images, text=text, return_tensors='pt')
            context = (sizes, labels, text)
        return ops.move_inputs(inputs, self.device, self.dtype), context

    def forward(self, inputs):
        return self.model(**inputs)

    def decode(self, outputs, context, threshold):
        decode = ops.decode_dino if self.family == 'grounding_dino' else ops.decode_omdet
        rows = decode(self.processor, outputs, *context, self.ids, self.limit)
        return format_rows(rows, threshold)
