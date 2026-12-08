class PromptedImagePreprocessor:
    def preprocess(self, requests, bundle):
        allowed={"image-point","image-box","volume-box"}
        for request in requests:
            if request["kind"] not in allowed: raise ValueError(f"Unsupported image prompt {request['kind']}")
        return requests
