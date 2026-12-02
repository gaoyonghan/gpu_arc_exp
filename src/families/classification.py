class ImageClassifierAdapter:
    """Contract called by the task pipeline for an image-classification lineage."""

    @classmethod
    def load(cls, model_record, runtime):
        raise NotImplementedError

    def preprocess(self, images):
        raise NotImplementedError

    def move_inputs(self, inputs, runtime):
        """Move tensor inputs to the runtime device when the adapter needs it."""
        return runtime.move_batch(inputs)

    def forward(self, inputs):
        raise NotImplementedError

    def decode(self, model_output, top_k):
        raise NotImplementedError
