"""Assemble DETR modules under the parameter names used by published checkpoints."""
from torch import nn
from transformers.models.detr.modeling_detr import (
    DetrConvEncoder, DetrConvModel, DetrDecoder, DetrEncoder, DetrForObjectDetection,
    DetrMLPPredictionHead, DetrModel, DetrPreTrainedModel, build_position_encoding,
)


class QueryTransformer(DetrModel):
    def __init__(self, config):
        DetrPreTrainedModel.__init__(self, config)
        backbone = DetrConvEncoder(config)
        self.backbone = DetrConvModel(backbone, build_position_encoding(config))
        self.input_projection = nn.Conv2d(backbone.intermediate_channel_sizes[-1], config.d_model, 1)
        self.query_position_embeddings = nn.Embedding(config.num_queries, config.d_model)
        self.encoder = DetrEncoder(config)
        self.decoder = DetrDecoder(config)
        self.post_init()


class QueryDetector(DetrForObjectDetection):
    def __init__(self, config):
        DetrPreTrainedModel.__init__(self, config)
        self.model = QueryTransformer(config)
        self.class_labels_classifier = nn.Linear(config.d_model, config.num_labels + 1)
        self.bbox_predictor = DetrMLPPredictionHead(
            config.d_model, config.d_model, config.box_dimensions, config.box_head_layers
        )
        self.post_init()
