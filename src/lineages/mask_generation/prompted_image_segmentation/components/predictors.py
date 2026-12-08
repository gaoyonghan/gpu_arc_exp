"""Loaded image predictors shared by requests and benchmark iterators."""

from src.runtime.torch_backend import native_source_path


class SamPredictor:
    def __init__(self, runtime):
        from transformers import SamModel, SamProcessor

        self.runtime = runtime
        self.processor = SamProcessor.from_pretrained(
            runtime.model, local_files_only=True
        )
        self.model = (
            SamModel.from_pretrained(runtime.model, local_files_only=True)
            .to(runtime.args.device)
            .eval()
        )
        self.timer = runtime.forward_timing
        self.timer.watch(self.model, "get_image_embeddings")
        self.timer.watch(self.model)
        self.cached_image = None
        self.cached_inputs = None
        self.cached_embedding = None

    def image_embedding(self, image):
        inputs = self.processor(image, return_tensors="pt")
        embedding = self.model.get_image_embeddings(
            inputs["pixel_values"].to(self.runtime.args.device)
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
        labels = torch.ones(
            (1, len(points), 1), dtype=torch.int64, device=coordinates.device
        )
        output = self.model(
            image_embeddings=embedding,
            input_points=coordinates,
            input_labels=labels,
            multimask_output=True,
        )
        best = output.iou_scores[0].argmax(-1)
        chosen = output.pred_masks[
            0, torch.arange(len(points), device=coordinates.device), best
        ]
        return (
            self.processor.image_processor.post_process_masks(
                chosen[None, :, None],
                inputs["original_sizes"],
                inputs["reshaped_input_sizes"],
            )[0][:, 0]
            .cpu()
            .numpy()
        )

    def image(self, image, request):
        import torch

        medical = self.runtime.context.spec["backend"] == "medical"
        if request["kind"] == "image-point":
            # Consecutive prompts for one benchmark image share its encoder result.
            return self.point_batch(image, [request])
        prompt = (
            {"input_points": [[request["point"]]], "input_labels": [[1]]}
            if request["kind"] == "image-point"
            else {"input_boxes": [[request["box"]]]}
        )
        inputs = self.processor(image, return_tensors="pt", **prompt)
        with torch.inference_mode():
            output = self.model(
                **{k: v.to(self.runtime.args.device) for k, v in inputs.items()},
                multimask_output=not medical,
            )
        masks = self.processor.image_processor.post_process_masks(
            output.pred_masks.cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
        )[0]
        candidate = 0 if medical else int(output.iou_scores.reshape(-1).argmax())
        return [masks.reshape(-1, image.height, image.width)[candidate].numpy()]

    def point_batch(self, image, requests):
        key = requests[0]["image"]
        if self.cached_image != key:
            self.cached_inputs, self.cached_embedding = self.image_embedding(image)
            self.cached_image = key
        return list(self.points(self.cached_inputs, self.cached_embedding,
                                [request["point"] for request in requests]))


class FinegrainPredictor:
    def __init__(self, runtime, imports):
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code/refiners/src", "refiners"
            )
        )
        from refiners.solutions import BoxSegmenter

        self.model = BoxSegmenter(
            weights=runtime.model / "model.safetensors",
            device=runtime.args.device,
            margin=0.05,
        )
        runtime.forward_timing.watch(self.model.model)

    def box(self, image, box):
        return self.model(image, box_prompt=tuple(box))

    def image(self, image, request):
        import numpy as np

        return [np.asarray(self.box(image, request["box"])) >= 128]



"""A resident Transformers.js model with a JSON-lines control channel."""

import json
import os
import shutil
import subprocess
import sys
import threading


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
        module_root = runtime.root / "weight/test_code/node_modules"
        link = runtime.work / "node_modules"
        if not link.exists() and not link.is_symlink(): link.symlink_to(module_root, target_is_directory=True)
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(runtime.context.node_source)
        # The CUDA libraries installed with Torch must also be visible to Node.
        from pathlib import Path
        library_dirs = [str(path) for base in sys.path for path in Path(base).glob("nvidia/*/lib") if path.is_dir()]
        child_env = dict(os.environ)
        child_env["LD_LIBRARY_PATH"] = os.pathsep.join(library_dirs + [child_env.get("LD_LIBRARY_PATH", "")])
        self.child = subprocess.Popen(
            [
                node,
                str(script),
                "--worker",
                str(runtime.root / "weight"),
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
        pixels=((np.clip(volume,-160,240)+160)/400*255).astype(np.uint8)
        labels=np.zeros_like(pixels,dtype=np.uint8)
        for item in request["boxes"]:
            z=item["slice"]
            image=Image.fromarray(np.repeat(pixels[z,:,:,None],3,axis=2))
            mask=bundle.predictor.image(image,{"kind":"image-box","box":item["box"]})[0].astype(bool)
            labels[z][mask]=item["label"]
        return [{"sample_id":f"{request['sample_id']}:{label}","prediction":labels==label}
                for label in request["object_ids"]]
