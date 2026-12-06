import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.lineages.detection.components.registry import resolve


class CallContract(unittest.TestCase):
    def test_named_and_positional_inputs_keep_identity(self):
        image, mask = object(), object()
        for args, kwargs in [((image,), {}), ((), {'pixel_values': image, 'pixel_mask': mask}),
                             ((image, (17, 29, 3)), {})]:
            with self.subTest(kwargs=list(kwargs)):
                output = SimpleNamespace(logits=object(), pred_boxes=object())
                model = Mock(return_value=output)
                self.assertIs(resolve('forward', 'forward')(model, *args, **kwargs), output)
                model.assert_called_once_with(*args, **kwargs)

    def test_onnx_preserves_feed_and_output_order(self):
        outputs = [object(), object()]
        session = Mock()
        session.run.return_value = outputs
        feeds = {'pixel_mask': object(), 'pixel_values': object()}
        fn = resolve('forward', 'run_graph')
        self.assertIs(fn(session, feeds), outputs)
        session.run.assert_called_once_with(None, feeds)
        names = ['pred_boxes', 'logits']
        self.assertIs(fn(session, feeds, output_names=names), outputs)
        session.run.assert_called_with(names, feeds)
