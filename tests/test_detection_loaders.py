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

    def test_graph_contract_preserves_dynamic_dimensions_and_type(self):
        path = Path(__file__).parent / 'fixtures' / 'mask_identity.onnx'
        session = ops.open_onnx_session(path, ['CPUExecutionProvider'], required_provider='CPUExecutionProvider')
        signature = ops.read_graph_signature(session)
        self.assertEqual(signature['inputs']['pixel_mask'], {'type': 'tensor(int64)', 'shape': ('batch', 64, 64)})
        self.assertIn('mask_out', signature['outputs'])
        with self.assertRaises(RuntimeError):
            ops.open_onnx_session(path, ['CPUExecutionProvider'], required_provider='NeverRegisteredProvider')
