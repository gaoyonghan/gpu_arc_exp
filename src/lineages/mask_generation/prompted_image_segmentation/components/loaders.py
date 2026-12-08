import json
import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from src.runtime.torch_backend import ForwardTiming, TimingJournal, native_source_path

class ModelBundle:
    def __init__(self, record, model_path, runtime, runtime_config, output_dir):
        self.model = Path(model_path).resolve()
        self.root = self.model.parent
        self.backend = runtime
        self.spec = dict(record["options"])
        for key, value in runtime_config.get("native_options", {}).items():
            self.spec[key] = value
        self.args = SimpleNamespace(device="cuda" if str(runtime.device)=="cuda:0" else str(runtime.device),
                                    batch_size=runtime_config.get("batch_size", 1), max_samples=0, run_id=uuid.uuid4().hex)
        driver = self.root / "inference.mjs"
        self.context = SimpleNamespace(
            spec=self.spec,
            node_source=driver.read_text(),
        )
        self.context.paths = SimpleNamespace(project_path=lambda value: Path(value).resolve())
        self.work = Path(runtime_config.get("work_dir", Path(output_dir)/"runtime"))
        self.work.mkdir(parents=True, exist_ok=True)
        self.result = self.work/"native_predictions"
        self.result.mkdir(exist_ok=True)
        self.forward_timing = ForwardTiming(self.args.device)
        journal_path = self.work/"forward_time.json"
        journal_path.write_text("{}\n")
        self.forward_journal = TimingJournal(journal_path)
        self.resources = ExitStack()
        self.resources.callback(self.forward_timing.close)
        self.predictor = None
        import torch
        if runtime.device.type == "cuda":
            torch.cuda.set_device(runtime.device)
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(runtime.device)
        self.resources.enter_context(native_source_path(self.root))

    def close(self):
        self.predictor = None
        self.resources.close()

    def execution_info(self):
        import torch
        forward = self.forward_timing.seconds
        if not forward and self.forward_journal.path.exists():
            forward = sum(row["total_latency_s"] for row in json.loads(self.forward_journal.path.read_text()).values())
        details = {"device": str(self.backend.device), "native_backend": self.spec["backend"], "forward_seconds":forward,
                   "torch_version":torch.__version__, "cuda_runtime":torch.version.cuda, "native_options":self.spec}
        if self.backend.device.type=="cuda":
            details.update(gpu_name=torch.cuda.get_device_name(self.backend.device),
                           torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.backend.device),
                           torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.backend.device))
        predictor = self.predictor
        if hasattr(predictor, "child"):
            import subprocess
            details["native_worker_pid"] = predictor.child.pid
            try:
                table = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"], text=True)
                memory = [int(line.split(',')[1])*1024*1024 for line in table.splitlines() if int(line.split(',')[0])==predictor.child.pid]
                details["native_worker_gpu_memory_bytes"] = memory[0] if memory else 0
            except (OSError, ValueError, subprocess.CalledProcessError):
                details["native_worker_gpu_memory_bytes"] = None
        return details

class PromptedImageLoader:
    def load(self, record, model_path, runtime, runtime_config, output_dir):
        from .predictors import SamPredictor, FinegrainPredictor, NodePredictor
        bundle = ModelBundle(record, model_path, runtime, runtime_config, output_dir)
        try:
            backend = bundle.spec["backend"]
            if backend in {"slim_onnx","sam3_onnx"}:
                bundle.predictor = NodePredictor(bundle)
                bundle.resources.callback(bundle.predictor.close)
            elif backend=="finegrain": bundle.predictor=FinegrainPredictor(bundle,bundle.resources)
            else: bundle.predictor=SamPredictor(bundle)
            return bundle
        except Exception:
            bundle.close()
            raise
