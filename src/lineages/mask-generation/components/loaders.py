import json
import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from ..native_runtime import ForwardTiming, TimingJournal, native_source_path

def checked_checkpoint(directory, checkpoint):
    kind = checkpoint["type"]
    if kind == "onnx":
        graphs = checkpoint["files"]
        if set(graphs) != {"onnx/vision_encoder.onnx", "onnx/prompt_encoder_mask_decoder.onnx"}:
            raise ValueError("Unexpected Transformers.js SAM graph names")
        files = graphs + checkpoint["external_data"]
    elif kind in {"safetensors", "torch"}:
        files = [checkpoint["file"], *checkpoint.get("shards", [])]
    else:
        raise ValueError(f"Unsupported checkpoint type: {kind}")
    if kind == "safetensors" and not files[0].endswith((".safetensors", ".safetensors.index.json")):
        raise ValueError("Expected a safetensors file or sharded index")
    if kind == "torch" and not files[0].endswith((".pt", ".bin", ".pth")):
        raise ValueError("Unexpected torch checkpoint format")
    for filename in files:
        if not (directory / filename).is_file():
            raise FileNotFoundError(directory / filename)
    if "shards" in checkpoint:
        index = json.loads((directory / checkpoint["file"]).read_text())
        if set(index["weight_map"].values()) != set(checkpoint["shards"]):
            raise ValueError("Shard list does not match the safetensors index")
    return files[0]


def operations(steps):
    options = {step["type"]: step.get("kwargs", {}) for step in steps}
    if len(options) != len(steps):
        raise ValueError("Duplicate operation in mask configuration")
    return options


class ModelBundle:
    def __init__(self, record, model_path, runtime, runtime_config, output_dir):
        self.model = Path(model_path).resolve()
        self.root = self.model.parent
        self.backend = runtime
        network = record["network"]
        self.network = network["kwargs"]
        self.checkpoint = checked_checkpoint(self.model, record["checkpoint"])
        self.forward = record["forward"]
        self.recipe = record
        self.inputs = {name: operations(steps) for name, steps in record["preprocess"].items()}
        self.post = operations(record["postprocess"])
        if self.post["encode_mask"]["format"] != "coco_rle":
            raise ValueError("The mask evaluator requires COCO RLE")
        self.spec = {"backend": network["type"], "checkpoint": self.checkpoint}
        if "repo" in self.network:
            self.spec["repo"] = self.network["repo"]
        if "config_file" in self.network:
            self.spec["config"] = self.network["config_file"]
        if network["type"] == "video":
            import yaml
            yaml_path = self.root / "_shared_test_resources/code" / self.spec["repo"] / "sam2" / self.spec["config"]
            if yaml.safe_load(yaml_path.read_text())["model"] != self.network["config"]:
                raise ValueError(f"Network configuration differs from {yaml_path.name}")
        if network["type"] == "falcon":
            if json.loads((self.model / "model_args.json").read_text()) != self.network["config"]:
                raise ValueError("Falcon architecture differs from model_args.json")
            self.spec["execution_profile"] = {
                "engine": self.network["engine"],
                "inference": {**self.forward, **self.inputs["pixels"]["resize_long_edge"],
                              "patchify": self.inputs["pixels"]["patchify"],
                              "nms_threshold": self.post["nms"]["iou_threshold"]},
            }
        for key, value in runtime_config.get("native_options", {}).items():
            self.spec[key] = value
        self.args = SimpleNamespace(device="cuda" if str(runtime.device)=="cuda:0" else str(runtime.device),
                                    batch_size=runtime_config.get("batch_size", 1), max_samples=0, run_id=uuid.uuid4().hex)
        driver = self.root / "inference.mjs"
        self.context = SimpleNamespace(
            spec=self.spec,
            node_source=driver.read_text() if self.spec["backend"] in {"slim_onnx", "sam3_onnx"} else None,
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
        details["recipe"] = self.recipe
        details["batch_size"] = self.args.batch_size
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


class TextGuidedLoader:
    def load(self,record,model_path,runtime,runtime_config,output_dir):
        from .predictors import GoldPredictor, FalconPredictor
        bundle=ModelBundle(record,model_path,runtime,runtime_config,output_dir)
        try:
            factories={"gold":GoldPredictor,"falcon":FalconPredictor}
            bundle.predictor=factories[bundle.spec["backend"]](bundle,bundle.resources)
            return bundle
        except Exception:
            bundle.close()
            raise


class VideoObjectLoader:
    def load(self,record,model_path,runtime,runtime_config,output_dir):
        from .predictors import VideoPredictor
        bundle=ModelBundle(record,model_path,runtime,runtime_config,output_dir)
        try:
            bundle.predictor=VideoPredictor(bundle,bundle.resources)
            return bundle
        except Exception:
            bundle.close()
            raise


LOADERS = {
    "prompted_image_loader": PromptedImageLoader,
    "text_guided_loader": TextGuidedLoader,
    "video_object_loader": VideoObjectLoader,
}
