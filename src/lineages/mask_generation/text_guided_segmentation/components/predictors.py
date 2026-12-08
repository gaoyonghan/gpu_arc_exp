from src.runtime.torch_backend import native_source_path
class GoldPredictor:
    def __init__(self, runtime, imports):
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code/sam3", "sam3"
            )
        )
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = runtime.args.device
        model = build_sam3_image_model(
            checkpoint_path=str(runtime.model / "sam3.pt"),
            bpe_path=str(
                runtime.root
                / "_shared_test_resources/code/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
            ),
            load_from_HF=False,
            device=self.device,
        )
        for owner, name in (
            (model.backbone, "forward_image"),
            (model.backbone, "forward_text"),
            (model, "forward_grounding"),
        ):
            runtime.forward_timing.watch(owner, name)
        self.processor = Sam3Processor(
            model, confidence_threshold=0.3, device=self.device
        )

    def image(self, image, request):
        import torch

        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")
            ),
        ):
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(request["text"], state=state)
        return [
            x.reshape(image.height, image.width)
            for x in output["masks"].detach().cpu().numpy()
        ]



"""PBench prediction export. No F1/IoU scoring and no image-file export."""

import json
from pathlib import Path


def load_samples(dataset, limit):
    from datasets import load_dataset

    files = sorted(str(p) for p in (Path(dataset) / "data").glob("level_0-*.parquet"))
    if not files:
        raise FileNotFoundError("PBench level_0 Parquet files are missing")
    samples = load_dataset("parquet", data_files=files, split="train")
    return samples.select(range(min(limit, len(samples)))) if limit else samples


def resized(image, maximum):
    from PIL import Image

    width, height = image.size
    if max(width, height) == maximum:
        return image
    scale = maximum / max(width, height)
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS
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
                image=resized(image, options["max_dimension"]),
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
        coord_dedup_threshold=0.01,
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
                prediction = nms(prediction, 0.5)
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
            ImageProcessor(patch_size=16, merge_size=1),
            max_seq_length=model_args.max_seq_len,
            capture_cudagraph=options["cudagraph"],
            **profile["engine"],
        )
    return engine, tokenizer


class FalconPredictor:
    def __init__(self, runtime, imports):
        from src.runtime.torch_backend import native_source_path

        imports.enter_context(native_source_path(runtime.root))
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code/Falcon-Perception",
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
