"""Native predictors for prompt, text and video segmentation."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from ..native_runtime import native_source_path


class SamPredictor:
    def __init__(self, runtime):
        from transformers import SamConfig, SamImageProcessor, SamModel, SamProcessor

        self.runtime = runtime
        kwargs = runtime.network
        if kwargs["model_class"] != "SamModel" or kwargs["processor"] != "SamProcessor":
            raise ValueError("SAM weights require SamModel and SamProcessor")
        pixels = runtime.inputs["pixels"]
        if runtime.checkpoint not in {"model.safetensors", "pytorch_model.bin"}:
            raise ValueError("SamModel.from_pretrained requires standard local checkpoint names")
        processor = SamImageProcessor(
            size=pixels["resize"]["size"],
            resample=pixels["resize"]["resample"],
            rescale_factor=pixels["rescale"]["factor"],
            image_mean=pixels["normalize"]["mean"],
            image_std=pixels["normalize"]["std"],
            pad_size=pixels["pad"]["size"],
        )
        self.processor = SamProcessor(processor)
        self.threshold = runtime.post["restore_size"]["mask_threshold"]
        self.selection = runtime.post["select_mask"]["strategy"]
        if self.selection not in {"first", "highest_iou"}:
            raise ValueError(f"Unknown SAM candidate selection: {self.selection}")
        self.model = SamModel.from_pretrained(
            runtime.model,
            config=SamConfig.from_dict(dict(kwargs["config"])),
            local_files_only=True,
            use_safetensors=runtime.checkpoint.endswith(".safetensors"),
        ).to(runtime.args.device).eval()
        self.timer = runtime.forward_timing
        self.timer.watch(self.model, "get_image_embeddings")
        self.timer.watch(self.model)
        self.cached_image = None
        self.cached_inputs = None
        self.cached_embedding = None

    def image_embedding(self, image):
        inputs = self.processor(image, return_tensors="pt")
        embedding = self.model.get_image_embeddings(
            inputs[self.runtime.forward["input_field"]].to(self.runtime.args.device)
        )
        return inputs, embedding

    def points(self, inputs, embedding, points):
        import torch

        height, width = inputs["original_sizes"][0].tolist()
        new_height, new_width = inputs["reshaped_input_sizes"][0].tolist()
        coordinates = torch.tensor(
            [[[[x * new_width / width, y * new_height / height]] for x, y in points]],
            dtype=torch.float32,
            device=self.runtime.args.device,
        )
        labels = torch.full(
            (1, len(points), 1), self.runtime.inputs["prompts"]["image-point"]["label"],
            dtype=torch.int64, device=coordinates.device
        )
        output = self.model(
            image_embeddings=embedding,
            input_points=coordinates,
            input_labels=labels,
            multimask_output=self.runtime.forward["multimask_output"],
        )
        best = output.iou_scores[0].argmax(-1)
        if self.selection == "first":
            best.zero_()
        chosen = output.pred_masks[
            0, torch.arange(len(points), device=coordinates.device), best
        ]
        return (
            self.processor.image_processor.post_process_masks(
                chosen[None, :, None],
                inputs["original_sizes"],
                inputs["reshaped_input_sizes"],
                mask_threshold=self.threshold,
            )[0][:, 0]
            .cpu()
            .numpy()
        )

    def image(self, image, request):
        import torch

        if request["kind"] == "image-point":
            return self.point_batch(image, [request])
        inputs = self.processor(image, return_tensors="pt", input_boxes=[[request["box"]]])
        with torch.inference_mode():
            output = self.model(
                **{k: v.to(self.runtime.args.device) for k, v in inputs.items()},
                multimask_output=self.runtime.forward["multimask_output"],
            )
        masks = self.processor.image_processor.post_process_masks(
            output.pred_masks.cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
            mask_threshold=self.threshold,
        )[0]
        candidate = 0 if self.selection == "first" else int(output.iou_scores.reshape(-1).argmax())
        return [masks.reshape(-1, image.height, image.width)[candidate].numpy()]

    def point_batch(self, image, requests):
        key = requests[0]["image"]
        if self.cached_image != key or not self.runtime.forward["cache_image_embedding"]:
            self.cached_inputs, self.cached_embedding = self.image_embedding(image)
            self.cached_image = key
        return list(self.points(self.cached_inputs, self.cached_embedding,
                                [request["point"] for request in requests]))


class FinegrainPredictor:
    def __init__(self, runtime, imports):
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code" / runtime.spec["repo"] / "src", "refiners"
            )
        )
        from refiners.solutions import BoxSegmenter

        self.model = BoxSegmenter(
            weights=runtime.model / runtime.checkpoint,
            device=runtime.args.device,
            margin=runtime.inputs["pixels"]["crop_pad"]["margin"],
        )
        self.box_field = runtime.forward["input_field"]
        self.inclusive = runtime.post["threshold"]["inclusive"]
        self.threshold = runtime.post["threshold"]["value"]
        runtime.forward_timing.watch(self.model.model)

    def box(self, image, box):
        return self.model(image, **{self.box_field: tuple(box)})

    def image(self, image, request):
        import numpy as np

        values = np.asarray(self.box(image, request["box"]))
        return [values >= self.threshold if self.inclusive else values > self.threshold]


class NodePredictor:
    def __init__(self, runtime):
        self.runtime = runtime
        node = os.environ.get("MASK_NODE_BINARY") or shutil.which("node")
        if not node:
            raise RuntimeError("Node.js 20+ is required")
        major = int(
            subprocess.check_output(
                [node, "-p", 'process.versions.node.split(".")[0]'], text=True
            )
        )
        if major < 20:
            raise RuntimeError("Node.js 20+ is required")
        script = runtime.work / "inference.mjs"
        module_root = runtime.model / "test_code/node_modules"
        link = runtime.work / "node_modules"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(os.path.relpath(module_root, link.parent), target_is_directory=True)
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(runtime.context.node_source)
        # The CUDA libraries installed with Torch must also be visible to Node.
        library_dirs = [str(path) for base in sys.path for path in Path(base).glob("nvidia/*/lib") if path.is_dir()]
        child_env = dict(os.environ)
        child_env["MASK_ONNX_OPTIONS"] = json.dumps({
            "dtype": runtime.network["dtype"],
            "label": runtime.inputs["prompts"]["image-point"]["label"],
            "threshold": runtime.post["threshold"]["value"],
            "selection": runtime.post["select_mask"]["strategy"],
            "binarize": runtime.post["restore_size"]["binarize"],
            "inputField": runtime.forward["input_field"],
        })
        child_env["LD_LIBRARY_PATH"] = os.pathsep.join(library_dirs + [child_env.get("LD_LIBRARY_PATH", "")])
        self.child = subprocess.Popen(
            [
                node,
                str(script),
                "--worker",
                str(runtime.model),
                runtime.context.spec["backend"],
                runtime.args.device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
            bufsize=1,
        )
        self.sequence = 0
        self.log = threading.Thread(target=self._logs, args=(sys.stderr,), daemon=True)
        self.log.start()

    def _logs(self, destination):
        for line in self.child.stderr:
            print(line, end="", file=destination, flush=True)

    def infer(self, dataset, manifest, output, batch_size):
        self.sequence += 1
        command = {
            "id": self.sequence,
            "dataset_root": str(dataset),
            "manifest": str(manifest),
            "output": str(output),
            "batch_size": batch_size,
        }
        self.child.stdin.write(json.dumps(command) + "\n")
        self.child.stdin.flush()
        response = self.child.stdout.readline()
        if not response:
            raise RuntimeError(f"Node worker exited with {self.child.wait()}")
        value = json.loads(response)
        if value["id"] != self.sequence:
            raise RuntimeError("Unexpected Node response id")
        if not value["ok"]:
            raise RuntimeError(value["error"])

    def image(self, image, request):
        path = self.runtime.context.paths.project_path(request["image"])
        manifest = self.runtime.work / "request.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "sample_id": "0",
                    "image": path.name,
                    "point": request["point"],
                    "original": {},
                }
            )
            + "\n"
        )
        output = self.runtime.result / f"request_{self.sequence + 1}.jsonl"
        try:
            self.infer(path.parent, manifest, output, 1)
            record = json.loads(output.read_text())
            self.runtime.forward_timing.seconds += record["forward_latency_s"]
            return [record["prediction"]]
        finally:
            output.unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)

    def close(self):
        try:
            self.child.stdin.close()
        except BrokenPipeError:
            pass  # The exited worker no longer has a stdin reader.
        try:
            self.child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.child.terminate()
            self.child.wait()
        self.log.join()
        self.child.stdout.close()
        self.child.stderr.close()


class PromptedImagePredictor:
    def predict(self, bundle, requests):
        from itertools import groupby
        from PIL import Image

        rows = []
        for (kind, image_path), group in groupby(requests, key=lambda row: (row["kind"], row.get("image"))):
            group = list(group)
            if kind == "image-point" and bundle.spec["backend"] == "sam_hf":
                with Image.open(image_path) as image:
                    masks = bundle.predictor.point_batch(image.convert("RGB"), group)
                if len(masks) != len(group):
                    raise ValueError("Native decoder returned an unexpected mask count")
                rows.extend({"sample_id":request["sample_id"], "prediction":mask,
                             "group":request.get("group", request["sample_id"])}
                            for request, mask in zip(group, masks))
                continue
            for request in group:
                if kind == "volume-box":
                    rows.extend(self.volume(bundle, request))
                    continue
                with Image.open(request["image"]) as image:
                    mask = bundle.predictor.image(image.convert("RGB"), request)[0]
                rows.append({"sample_id":request["sample_id"], "prediction":mask,
                             "group":request.get("group", request["sample_id"])})
        return rows

    def volume(self,bundle,request):
        import numpy as np
        import SimpleITK as sitk
        from PIL import Image
        volume=sitk.GetArrayFromImage(sitk.ReadImage(request["volume_file"])).astype(np.float32)
        volume=volume[request["slice_indices"]]
        window = bundle.inputs["pixels"]["window"]
        low, high = window["minimum"], window["maximum"]
        if high <= low:
            raise ValueError("Invalid volume window limits")
        pixels = ((np.clip(volume, low, high) - low) / (high - low) * 255).astype(np.uint8)
        labels=np.zeros_like(pixels,dtype=np.uint8)
        for item in request["boxes"]:
            z=item["slice"]
            image=Image.fromarray(np.repeat(pixels[z,:,:,None],3,axis=2))
            mask=bundle.predictor.image(image,{"kind":"image-box","box":item["box"]})[0].astype(bool)
            labels[z][mask]=item["label"]
        return [{"sample_id":f"{request['sample_id']}:{label}","prediction":labels==label}
                for label in request["object_ids"]]


class GoldPredictor:
    def __init__(self, runtime, imports):
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code" / runtime.spec["repo"], "sam3"
            )
        )
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = runtime.args.device
        model = build_sam3_image_model(
            checkpoint_path=str(runtime.model / runtime.checkpoint),
            bpe_path=str(
                runtime.root
                / "_shared_test_resources/code" / runtime.spec["repo"] / runtime.network["bpe_path"]
            ),
            load_from_HF=False,
            enable_segmentation=runtime.network["enable_segmentation"],
            enable_inst_interactivity=runtime.network["enable_inst_interactivity"],
            compile=runtime.network["compile"],
            device=self.device,
        )
        for owner, name in (
            (model.backbone, "forward_image"),
            (model.backbone, "forward_text"),
            (model, "forward_grounding"),
        ):
            runtime.forward_timing.watch(owner, name)
        self.processor = Sam3Processor(
            model, resolution=runtime.inputs["pixels"]["resize"]["size"][0],
            confidence_threshold=runtime.post["filter_instances"]["confidence_threshold"],
            device=self.device,
        )
        self.field = runtime.post["select_output"]["field"]
        self.threshold = runtime.post["threshold"]["value"]
        self.dtype = runtime.forward["autocast_dtype"]

    def image(self, image, request):
        import torch

        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda", dtype=getattr(torch, self.dtype), enabled=self.device.startswith("cuda")
            ),
        ):
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(request["text"], state=state)
        return [
            x.reshape(image.height, image.width)
            for x in (output[self.field] > self.threshold).detach().cpu().numpy()
        ]


def resized(image, maximum, resample):
    from PIL import Image

    width, height = image.size
    if max(width, height) == maximum:
        return image
    scale = maximum / max(width, height)
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))), resample
    )


def predict_samples(
    engine,
    tokenizer,
    samples,
    options,
    output,
    *,
    sequence_type,
    sampling_type,
    prompt_builder,
    timer,
):
    """Keep the native joint scheduling and ordered requests without GT scoring."""
    from PIL import Image

    from .postprocessors import nms, resize_rle

    sequences, sizes = [], []
    for i in range(len(samples)):
        sample = samples[i]
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        sizes.append(image.size)
        sequences.append(
            sequence_type(
                text=prompt_builder(sample["expression"], "segmentation"),
                image=resized(image, options["max_dimension"], options["resample"]),
                min_image_size=options["min_dimension"],
                max_image_size=options["max_dimension"],
                request_idx=i,
                task="segmentation",
            )
        )
    stop_ids = [tokenizer.eos_token_id]
    if hasattr(tokenizer, "end_of_query_token_id"):
        stop_ids.append(tokenizer.end_of_query_token_id)
    parameters = sampling_type(
        max_new_tokens=options["max_new_tokens"],
        stop_token_ids=stop_ids,
        coord_dedup_threshold=options["coord_dedup_threshold"],
        hr_upsample_ratio=options["hr_upsample_ratio"],
        shrink_image=options["shrink_image"],
    )
    timer.begin()
    engine.generate(
        sequences, sampling_params=parameters, use_tqdm=True, print_stats=True
    )
    timer.finish("pbench:level_0", len(sequences))
    output = Path(output)
    with output.open("w") as stream:
        for seq, (width, height) in zip(sequences, sizes):
            prediction = [
                resize_rle(x, height, width)
                for x in seq.output_aux.masks_rle
                if isinstance(x, dict) and "counts" in x
            ]
            if prediction:
                prediction = nms(prediction, options["nms_threshold"])
            record = {
                "sample_id": str(seq.request_idx),
                "prediction": prediction,
            }
            stream.write(
                json.dumps(
                    record,
                    default=lambda x: x.decode("ascii") if isinstance(x, bytes) else x,
                )
                + "\n"
            )


def load_engine(model_path, profile, device):
    import torch
    from falcon_perception import (
        load_and_prepare_model,
        setup_torch_config,
    )
    from falcon_perception.data import ImageProcessor
    from falcon_perception.paged_inference import (
        PagedInferenceEngine,
    )

    options = profile["inference"]
    setup_torch_config()
    with torch.inference_mode():
        model, tokenizer, model_args = load_and_prepare_model(
            hf_model_id="tiiuae/Falcon-Perception",
            hf_revision="main",
            hf_local_dir=str(model_path),
            device=device,
            dtype=options["dtype"],
            compile=options["compile"],
        )
        engine = PagedInferenceEngine(
            model,
            tokenizer,
            ImageProcessor(**options["patchify"]),
            max_seq_length=model_args.max_seq_len,
            capture_cudagraph=options["cudagraph"],
            **profile["engine"],
        )
    return engine, tokenizer


class FalconPredictor:
    def __init__(self, runtime, imports):

        imports.enter_context(native_source_path(runtime.root))
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code" / runtime.spec["repo"],
                "falcon_perception",
            )
        )
        import _forward_native

        self.runtime = runtime
        self.profile = runtime.context.spec["execution_profile"]
        self.engine, self.tokenizer = load_engine(
            runtime.model, self.profile, runtime.args.device
        )
        self.timer = _forward_native
        self.timer.configure(runtime.forward_journal.path)
        self.timer.watch_falcon(self.engine)
        imports.callback(self.timer.TIMER.close)

    def samples(self, samples, output):
        import torch
        from falcon_perception import build_prompt_for_task
        from falcon_perception.paged_inference import SamplingParams, Sequence

        with torch.inference_mode():
            predict_samples(
                self.engine,
                self.tokenizer,
                samples,
                self.profile["inference"],
                output,
                sequence_type=Sequence,
                sampling_type=SamplingParams,
                prompt_builder=build_prompt_for_task,
                timer=self.timer,
            )

    def image(self, image, request):
        output = self.runtime.result / "request.jsonl"
        self.samples([{"image": image, "expression": request["text"]}], output)
        self.runtime.forward_timing.seconds += self.timer.TIMER.seconds
        return json.loads(output.read_text())["prediction"]


class TextGuidedPredictor:
    def predict(self,bundle,requests):
        from PIL import Image
        result=[]
        for request in requests:
            with Image.open(request["image"]) as image:
                prediction=bundle.predictor.image(image.convert("RGB"),request)
            result.append({"sample_id":request["sample_id"],"prediction":prediction,"group":request.get("group",request["sample_id"])})
        return result


PACKAGE_BY_BACKEND = {"sam31": "sam3", "sec": "inference", "video": "sam2"}
RUNNER_BY_BACKEND = {
    "sam31": "test_code/vos_point_prompt_eval.py",
    "sec": "vos_evaluation/vos_inference.py",
    "video": "tools/vos_inference.py",
}


class VideoPredictor:
    def __init__(self, runtime, imports):
        self.runtime = runtime
        self.spec = runtime.context.spec
        self.backend = self.spec["backend"]
        repo = runtime.root / "_shared_test_resources/code" / self.spec["repo"]
        self.repo = repo
        imports.enter_context(native_source_path(runtime.root))
        package = PACKAGE_BY_BACKEND[self.backend]
        imports.enter_context(native_source_path(repo, package))
        imports.enter_context(native_source_path(runtime.model))
        import _forward_native

        self.timer = _forward_native
        self.timer.configure(runtime.forward_journal.path)
        imports.callback(self.timer.TIMER.close)
        runner_root = runtime.model if self.backend == "sam31" else repo
        path = runner_root / RUNNER_BY_BACKEND[self.backend]
        spec = importlib.util.spec_from_file_location("_mask_video_runner", path)
        self.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runner)
        self.predictor = self._load()

    def _load(self):
        if self.backend == "sam31":
            from sam3.model_builder import build_sam3_multiplex_video_predictor

            return build_sam3_multiplex_video_predictor(
                checkpoint_path=str(self.runtime.model / self.spec["checkpoint"]),
                bpe_path=str(self.repo / self.runtime.network["bpe_path"]),
                **{k: self.runtime.network[k] for k in (
                    "use_fa3", "use_rope_real", "compile", "warm_up", "max_num_objects", "multiplex_count"
                )},
            )
        if self.backend == "sec":
            import torch
            import importlib
            import sys
            from types import ModuleType
            from transformers import AutoTokenizer

            # This upstream repository uses a top-level package named
            # ``inference``, which collides with several other model packages.
            # Bind that name to this model's bundled source tree. Hydra also
            # resolves its SAM2 configs through ``inference.sam2.configs``.
            sec_root = self.repo / "inference"
            for name, module in tuple(sys.modules.items()):
                if name == "inference" or name.startswith("inference."):
                    origin = getattr(module, "__file__", None)
                    if not origin or not Path(origin).resolve().is_relative_to(sec_root):
                        del sys.modules[name]
            sec_package = ModuleType("inference")
            sec_package.__path__ = [str(sec_root)]
            sec_package.__package__ = "inference"
            sys.modules["inference"] = sec_package
            SeCConfig = importlib.import_module(
                "inference.configuration_sec"
            ).SeCConfig
            SeCModel = importlib.import_module("inference.modeling_sec").SeCModel
            config = SeCConfig.from_dict(dict(self.runtime.network["config"]))
            config.apply_postprocessing = self.runtime.network["apply_postprocessing"]
            config.hydra_overrides_extra = self.runtime.network["hydra_overrides_extra"]
            model = (
                SeCModel.from_pretrained(
                    self.runtime.model,
                    config=config,
                    torch_dtype=getattr(torch, self.runtime.network["torch_dtype"]),
                    use_flash_attn=self.runtime.network["use_flash_attn"],
                )
                .eval()
                .to("cuda")
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.runtime.model,
                trust_remote_code=True,
            )
            return model
        return self.runner.build_sam2_video_predictor(
            config_file=self.spec["config"],
            ckpt_path=str(self.runtime.model / self.spec["checkpoint"]),
            apply_postprocessing=self.runtime.network["apply_postprocessing"],
            hydra_overrides_extra=self.runtime.network["hydra_overrides_extra"],
        )

    def videos(self, frames, initial, videos, output):
        if self.backend == "sam31":
            return self.runner.run_videos(
                self.predictor,
                SimpleNamespace(
                    frames=frames,
                    annotations=initial,
                    output=output,
                    track_later_objects=self.runtime.forward["track_later_objects"],
                    per_object_png=self.runtime.post["decode_png"]["per_object"],
                    score_threshold=self.runtime.post["threshold"]["value"],
                ),
                videos,
            )
        for video in videos:
            arguments = dict(
                predictor=self.predictor,
                base_video_dir=str(frames),
                input_mask_dir=str(initial),
                output_mask_dir=str(output),
                video_name=video,
                score_thresh=self.runtime.post["threshold"]["value"],
                use_all_masks=self.runtime.forward["use_all_masks"],
                per_obj_png_file=self.runtime.post["decode_png"]["per_object"],
            )
            if self.backend == "sec":
                self.runner.vos_separate_inference_per_object(
                    tokenizer=self.tokenizer, **arguments
                )
            else:
                self.runner.vos_inference(**arguments)


class VideoObjectPredictor:
    def predict(self,bundle,requests):
        import numpy as np
        from PIL import Image
        result=[]
        for request in requests:
            name=request["video"]
            bundle.predictor.videos(Path(request["frames_dir"]),Path(request["initial_masks_dir"]),[name],bundle.result)
            for object_id in request["object_ids"]:
                for frame in request.get("score_frames_by_object",{}).get(str(object_id),request["score_frames"]):
                    if bundle.post["decode_png"]["per_object"]:
                        path=bundle.result/name/str(object_id)/(frame+".png")
                        with Image.open(path) as image: mask=np.asarray(image)>0
                    else:
                        path=bundle.result/name/(frame+".png")
                        with Image.open(path) as image: mask=np.asarray(image)==int(object_id)
                    result.append({"sample_id":f"{name}/{object_id}/{frame}.png","group":f"{name}/{object_id}","prediction":mask})
        return result


PREDICTORS = {
    "prompted_image_predictor": PromptedImagePredictor,
    "text_guided_predictor": TextGuidedPredictor,
    "video_object_predictor": VideoObjectPredictor,
}
