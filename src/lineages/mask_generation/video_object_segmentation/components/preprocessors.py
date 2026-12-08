class VideoObjectPreprocessor:
    def preprocess(self,requests,bundle):
        for row in requests:
            if row["kind"]!="video-mask":raise ValueError("Video propagation requires initial-mask requests")
        return requests
