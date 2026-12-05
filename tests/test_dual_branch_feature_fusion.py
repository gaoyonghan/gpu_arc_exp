import unittest

import torch
from torch import nn

from src.lineages.classification.dual_branch_feature_fusion.components.fusions import concatenate
from src.lineages.classification.dual_branch_feature_fusion.components.postprocessors import binary_probability
from src.lineages.classification.dual_branch_feature_fusion.pipeline import DualBranchNetwork


class DualBranchTests(unittest.TestCase):
    def test_order_is_preserved_when_encoders_are_swapped(self):
        identity, positive = nn.Identity(), nn.ReLU()
        left, right = torch.tensor([[-2.]]), torch.tensor([[-3.]])
        for a, b, expected in [(identity, positive, [-2., 0.]), (positive, identity, [0., -3.])]:
            model = DualBranchNetwork(a, b, concatenate, nn.Identity())
            self.assertEqual(model(left, right).tolist(), [expected])

    def test_zero_logit_uses_positive_class_at_the_threshold(self):
        results = binary_probability(torch.tensor([[0.], [-2.]]), top_k=1)
        self.assertEqual([row[0]['class_id'] for row in results], [1, 0])
        self.assertEqual(results[0], [{'class_id': 1, 'score': 0.5}])
