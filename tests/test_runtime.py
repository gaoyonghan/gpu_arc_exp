import unittest
from unittest.mock import Mock
from unittest.mock import patch

from src.runtime.torch_backend import TorchBackend


class TorchBackendTests(unittest.TestCase):
    def test_existing_single_cpu_device_form(self):
        backend = TorchBackend({"device": "cpu"})
        self.assertEqual(str(backend.device), "cpu")
        self.assertEqual(backend.device_ids, [])

    @patch("src.runtime.torch_backend.torch.nn.DataParallel")
    @patch("src.runtime.torch_backend.torch.cuda.device_count", return_value=2)
    @patch("src.runtime.torch_backend.torch.cuda.is_available", return_value=True)
    def test_multiple_devices_wrap_model_for_data_parallel(self, _available, _count, parallel):
        backend = TorchBackend({"devices": ["cuda:0", "cuda:1"]})
        model = Mock()
        model.to.return_value = model
        wrapped = backend.prepare_model(model)
        self.assertEqual(backend.device_ids, [0, 1])
        parallel.assert_called_once_with(model, device_ids=[0, 1], output_device=0)
        self.assertEqual(wrapped, parallel.return_value)

    def test_rejects_multiple_cpu_devices(self):
        with self.assertRaisesRegex(ValueError, "only for CUDA"):
            TorchBackend({"devices": ["cpu", "cpu:1"]})


if __name__ == "__main__":
    unittest.main()
