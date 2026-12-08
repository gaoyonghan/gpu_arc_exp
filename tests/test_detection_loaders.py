import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.lineages.detection.components import loaders as ops


class LoaderContracts(unittest.TestCase):
    def test_strict_checkpoint_and_namespace(self):
        import torch
        from src.runtime.torch_backend import TorchBackend
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'nested.pt'
            source = torch.nn.Linear(3, 2)
            target = ops.build_model(torch.nn.Linear, 3, 2)
            torch.save({'state_dict': {'model.' + k: v for k, v in source.state_dict().items()}}, path)
            state = ops.extract_state_dict(ops.read_checkpoint(path, mmap=True), 'state_dict')
            bound = ops.bind_state_dict(target, ops.strip_state_prefix(state, 'model.'))
            ready = ops.prepare_module(bound, TorchBackend({'device': 'cpu'}))
            self.assertFalse(ready.training)
            x = torch.tensor([[2., 3., 4.]])
            torch.testing.assert_close(source(x), ready(x))
            with self.assertRaises(RuntimeError):
                ops.bind_state_dict(target, {'weight': source.weight})
            with self.assertRaises(ValueError):
                ops.strip_state_prefix({'x': 1, 'model.x': 2}, 'model.')

    def test_trust_precedes_factory_and_hf_is_local(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / 'release.pt'
            p.write_bytes(b'example release')
            factory = Mock()
            with self.assertRaises(ValueError):
                ops.restore_serialized_module(factory, p, expected_sha256='0' * 64)
            factory.assert_not_called()
            ops.restore_serialized_module(factory, p, expected_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            factory.assert_called_once_with(str(p))
            ops.load_pretrained_local(factory, p.parent, trust_remote_code=False)
            factory.from_pretrained.assert_called_once_with(str(p.parent), local_files_only=True, trust_remote_code=False)

    def test_recipe_controls_nested_selection_and_tied_parameters(self):
        import torch

        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.left = torch.nn.Linear(2, 1, bias=False)
                self.right = self.left

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'nested.pt'
            weight = torch.tensor([[2., 4.]])
            torch.save({'ema': {'module.left.weight': weight}}, path)
            recipe = {'reader': {'type': 'read_checkpoint'},
                      'extract': {'type': 'extract_state_dict', 'key': 'ema'},
                      'transforms': [{'type': 'strip_state_prefix', 'prefix': 'module.'},
                                     {'type': 'restore_tied_parameters'}],
                      'bind': {'type': 'bind_state_dict'}}
            model = ops.bind_checkpoint(Shared(), path, recipe)
            self.assertIs(model.left.weight, model.right.weight)
            torch.testing.assert_close(model.right.weight, weight)
            recipe['transforms'].pop()
            with self.assertRaisesRegex(RuntimeError, 'right.weight'):
                ops.bind_checkpoint(Shared(), path, recipe)
            with self.assertRaisesRegex(ValueError, 'Conflicting values'):
                ops.restore_tied_parameters({'left.weight': weight, 'right.weight': weight + 1}, model=model)

    def test_reconstructed_buffer_value_and_remap_collision(self):
        import torch

        model = torch.nn.Linear(2, 2)
        position = torch.arange(5)
        model.register_buffer('position', position, persistent=False)
        state = {**model.state_dict(), 'position': position.clone()}
        self.assertNotIn('position', ops.drop_nonpersistent_buffers(state, model=model, names=['position']))
        state['position'] += 1
        with self.assertRaisesRegex(ValueError, 'position'):
            ops.drop_nonpersistent_buffers(state, model=model, names=['position'])
        with self.assertRaisesRegex(ValueError, 'collide'):
            ops.rename_state_keys({**state, 'old.weight': model.weight}, model=model,
                                  rules=[('^old[.]', '')])

    def test_transformers_constructor_preserves_nested_backbone_config(self):
        config = {'model_type': 'rt_detr', 'backbone_config': {'model_type': 'rt_detr_resnet'}}
        first = ops.build_transformers_config(config)
        second = ops.build_transformers_config(config)
        self.assertEqual(config['backbone_config']['model_type'], 'rt_detr_resnet')
        self.assertEqual(first.backbone_config.to_dict(), second.backbone_config.to_dict())

    def test_graph_contract_preserves_dynamic_dimensions_and_type(self):
        path = Path(__file__).parent / 'fixtures' / 'mask_identity.onnx'
        session = ops.open_onnx_session(path, ['CPUExecutionProvider'], required_provider='CPUExecutionProvider')
        signature = ops.read_graph_signature(session)
        self.assertEqual(signature['inputs']['pixel_mask'], {'type': 'tensor(int64)', 'shape': ('batch', 64, 64)})
        self.assertIn('mask_out', signature['outputs'])
        with self.assertRaises(RuntimeError):
            ops.open_onnx_session(path, ['CPUExecutionProvider'], required_provider='NeverRegisteredProvider')
