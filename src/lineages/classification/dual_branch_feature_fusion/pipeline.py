import torch
from torch import nn

from ..components.loaders import build_module
from ..components.postprocessors import build_postprocessor
from ..components.predictors import forward
from ..pipeline import ClassificationStages, build_batch_preprocessor, load_model


def concatenate(features, dim=-1):
    return torch.cat([x.float() for x in features], dim=dim)


FUSIONS = {"concatenate": concatenate}


class DualBackbone(nn.Module):
    def __init__(self, branches, fields, fusion, head):
        super().__init__()
        self.branches = nn.ModuleDict(branches)
        self.fields = fields
        self.fuse = FUSIONS[fusion["type"]]
        self.fusion_options = fusion.get("kwargs", {})
        self.head = head

    def forward(self, inputs):
        features = []
        for name, encoder in self.branches.items():
            encoded = encoder(inputs[name])
            field = self.fields[name]
            features.append(encoded[field] if field else encoded)
        return self.head(self.fuse(features, **self.fusion_options))


class DualBranchFeatureFusionLineage(ClassificationStages):
    @staticmethod
    def build_network(network, state, directory):
        branches = {
            s["input"]: build_module(s["encoder"], state) for s in network["branches"]
        }
        fields = {s["input"]: s.get("feature_field") for s in network["branches"]}
        return DualBackbone(
            branches, fields, network["fusion"], build_module(network["head"], state)
        )

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        model = load_model(spec, model_path, runtime, cls.build_network)
        return cls(
            model=model,
            preprocess=build_batch_preprocessor(spec, runtime),
            predict=cls.bind_forward(forward, runtime, spec["forward"]),
            postprocess=build_postprocessor(spec["postprocess"]),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        output = self.predict(self.model, inputs)
        return self.postprocess(output, top_k)
