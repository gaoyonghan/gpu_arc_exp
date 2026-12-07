import numpy as np


class RectangularBatches:
    def order_inputs(self, records, inputs):
        records = sorted(records, key=lambda row: row.get('sort_key', row['file_name']))
        ratios = []
        for row in records:
            with inputs.load(row) as image:
                ratios.append(image.height / image.width)
        return [records[i] for i in np.argsort(ratios)]
