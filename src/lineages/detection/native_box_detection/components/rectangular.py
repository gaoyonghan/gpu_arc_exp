import numpy as np


class RectangularBatches:
    def order_inputs(self, records, inputs):
        records = sorted(records, key=lambda row: row.get('sort_key', row['file_name']))
        ratios = []
        for row in records:
            with inputs.load(row) as image:
                ratios.append(image.height / image.width)
        return [records[i] for i in np.argsort(ratios)]

    def batch_shape(self, images):
        ratios = [image.height / image.width for image in images]
        extent = np.array([min(1, max(ratios)), min(1, 1 / min(ratios))])
        stride = self.model.stride
        return (np.ceil(extent * self.size / stride + 0.5).astype(int) * stride).tolist()

    @staticmethod
    def native_boxes(exported):
        boxes = []
        for item in exported:
            x, y, width, height = item['bbox']
            boxes.append({'class_id': item['category_id'], 'score': item['score'],
                          'bbox_xyxy': [x, y, x + width, y + height]})
        return boxes
