from .components.ultralytics import UltralyticsBoxes, load_ultralytics_model
from .components.yolov5 import YoloV5Boxes, local_yolov5_weights


class NativeBoxDetectionLineage:
    @staticmethod
    def from_record(record, model_path, backend):
        if len(backend.devices) != 1:
            raise ValueError("The native prediction adapter expects one device per process")

        device = backend.device
        options = record["options"]
        loader = record.get("components", {}).get("loader", "ultralytics")
        rectangular = options.get("rectangular_validation", False)

        if loader == "yoloe":
            from .components.yoloe import load_prompt_free

            return load_prompt_free(model_path, record["request"]["source_dir"], str(device), options)

        if loader == "yolov5":
            with local_yolov5_weights(model_path) as weights:
                if rectangular:
                    from .components.yolov5_rect import YoloV5RectBoxes

                    return YoloV5RectBoxes(weights, device, options)
                return YoloV5Boxes.from_weights(weights, device, options)

        model = load_ultralytics_model(model_path, loader)
        if rectangular:
            from .components.ultra_rect import UltraRectBoxes

            return UltraRectBoxes(model.model, device, options, loader)
        return UltralyticsBoxes(model.predict, options, str(device))
