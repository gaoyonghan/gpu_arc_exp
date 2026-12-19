class PromptedImagePreprocessor:
    required = {"image-point": "point", "image-box": "box", "volume-box": "boxes"}

    def preprocess(self, requests, bundle):
        for row in requests:
            kind = row["kind"]
            if kind not in self.required or kind not in bundle.inputs["prompts"]:
                raise ValueError(f"Unsupported prompt for {bundle.spec['backend']}: {kind}")
            if self.required[kind] not in row:
                raise ValueError(f"Missing {self.required[kind]} in {row['sample_id']}")
        return requests


class TextGuidedPreprocessor:
    def preprocess(self,requests,bundle):
        for row in requests:
            if row["kind"] not in bundle.inputs["prompts"] or row["kind"]!="image-text" or not row.get("text"):raise ValueError("Image-text requests require text prompts")
        return requests


class VideoObjectPreprocessor:
    def preprocess(self,requests,bundle):
        for row in requests:
            if row["kind"] not in bundle.inputs["prompts"] or row["kind"]!="video-mask":raise ValueError("Video propagation requires initial-mask requests")
        return requests


PREPROCESSORS = {
    "prompted_image_preprocessor": PromptedImagePreprocessor,
    "text_guided_preprocessor": TextGuidedPreprocessor,
    "video_object_preprocessor": VideoObjectPreprocessor,
}
