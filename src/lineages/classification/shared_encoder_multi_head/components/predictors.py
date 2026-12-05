class PooledFeaturePredictor:
    """Use the pooled encoder output as input to each classification head."""

    def encode(self, encoder, pixels):
        return encoder(pixels)

    def predict_head(self, head, features):
        return head(features)
