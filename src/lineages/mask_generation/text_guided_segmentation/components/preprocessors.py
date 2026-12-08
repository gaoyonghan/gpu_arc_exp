class TextGuidedPreprocessor:
    def preprocess(self,requests,bundle):
        for row in requests:
            if row["kind"]!="image-text" or not row.get("text"):raise ValueError("Image-text requests require text prompts")
        return requests
