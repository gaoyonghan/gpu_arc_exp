from .components.ultralytics import UltralyticsBoxes, load_ultralytics_model
from .components.yolov5 import YoloV5Boxes, local_yolov5_weights


class NativeBoxDetectionLineage:
    @staticmethod
    def from_record(record, model_path, backend):
        if len(backend.devices) != 1:
            raise ValueError("The native prediction adapter expects one device per process")

        device = backend.device
        options = record.get("options", {})
        loader = record.get("components", {}).get("loader", "ultralytics")
        rectangular = options.get("rectangular_validation", False)

        if loader == "onnx_yolo":
            from .components.onnx_yolo import OnnxYoloBoxes

            return OnnxYoloBoxes(model_path, device, record['box_recipe']['postprocess'])

        head = None
        if loader == "yoloe":
            from .components.yoloe import load_prompt_free

            native, head = load_prompt_free(model_path, record["request"]["source_dir"], str(device), options)
        elif loader == "yolov5":
            with local_yolov5_weights(model_path) as weights:
                if "rect_recipe" in record:
                    from .components.yolov5_rect import YoloV5RectBoxes

                    return YoloV5RectBoxes(weights, device, record["rect_recipe"])
                if "box_recipe" not in record:
                    return YoloV5Boxes.from_weights(weights, device, options)
                from .components.yolov5_rect import load_rect_detector

                network = load_rect_detector(weights, device, record["checkpoint"])
        else:
            model = load_ultralytics_model(model_path, loader, record.get("checkpoint_format"))
            native = model.model
        if "box_recipe" in record:
            from .components.configured_yolo import prepare_images, decode_boxes
            from ..components.predictors import forward

            if loader != "yolov5":
                from ultralytics.nn.autobackend import AutoBackend

                network = AutoBackend(native, device=device, fp16=options.get("half", False)).eval()
            runner = NativeBoxDetectionLineage()
            runner.model = network
            runner.threshold_head = head
            runner.preprocess = prepare_images
            runner.forward = forward
            runner.decode = decode_boxes
            runner.recipe = record["box_recipe"]
            if rectangular:
                from .components.rectangular import RectangularBatches

                runner.order_inputs = RectangularBatches().order_inputs
            return runner
        if rectangular:
            from .components.ultra_rect import UltraRectBoxes

            return UltraRectBoxes(model.model, device, options, loader)
        return UltralyticsBoxes(model.predict, options, str(device))

    def predict_batch(self, images, threshold):
        inputs, geometry = self.preprocess(images, self.model, self.recipe['preprocess'])
        if self.threshold_head is not None:
            self.threshold_head.conf = threshold
        raw = self.forward(self.model, inputs, augment=False)
        return self.decode(raw, geometry, threshold, self.recipe['postprocess'])
