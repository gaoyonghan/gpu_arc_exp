import unittest

import torch

from src.lineages.classification.direct_score_classification.components.postprocessors import (
    BinaryProbabilityPostprocessor,
    PerHeadTopKPostprocessor,
)


class ClassificationOutputTests(unittest.TestCase):
    def test_binary_threshold_keeps_positive_class_on_tie(self):
        output = BinaryProbabilityPostprocessor().postprocess(torch.tensor([[0.], [-2.]]), 1)
        self.assertEqual(output[0], [{'class_id': 1, 'score': 0.5}])
        self.assertEqual(output[1][0]['class_id'], 0)

    def test_each_attribute_ranks_its_own_classes(self):
        scores = {'age': torch.tensor([[0., 2., 1.]]), 'gender': torch.tensor([[4., 1.]])}
        row, = PerHeadTopKPostprocessor().postprocess(scores, 3)
        self.assertEqual([item['class_id'] for item in row['age']], [1, 2, 0])
        self.assertEqual([item['class_id'] for item in row['gender']], [0, 1])
