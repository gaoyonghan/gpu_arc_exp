import torch
from torch import nn

from ..components.loaders import build_module, load_embedding_graphs
from ..components.postprocessors import build_postprocessor
from ..components.predictors import cosine_similarity, encoded_features, forward, pool_templates
from ..components.preprocessors import build_image_transform, build_tokenizer, candidate_prompts, project_regions
from ..pipeline import ClassificationStages, build_batch_preprocessor, load_model


def concatenate(features, dim=-1):
    return torch.cat([x.float() for x in features], dim=dim)


FUSIONS = {'concatenate': concatenate, 'cosine_similarity': cosine_similarity}


class DualBackbone(nn.Module):
    def __init__(self, branches, fields, fusion, head):
        super().__init__()
        self.branches = nn.ModuleDict(branches)
        self.fields = fields
        self.fuse = FUSIONS[fusion['type']]
        self.fusion_options = fusion.get('kwargs', {})
        self.head = head

    def forward(self, inputs):
        features = []
        for name, encoder in self.branches.items():
            encoded = encoder(inputs[name])
            field = self.fields[name]
            features.append(encoded[field] if field else encoded)
        return self.head(self.fuse(features, **self.fusion_options))


def move_inputs(batch, runtime):
    if isinstance(batch, dict):
        return {key: runtime.move_batch(value) for key, value in batch.items()}
    return runtime.move_batch(batch)


class SharedEmbeddingFusion(nn.Module):
    """A dynamic image batch scored against a request-wide bank of candidate texts."""

    def __init__(self, encoder, branches, fusion):
        super().__init__()
        self.encoder = encoder
        self.branches = {s['input']: s for s in branches}
        if len(branches) != 2 or self.branches.keys() != {'image', 'text'}:
            raise ValueError('Expected an image branch and a text branch')
        self.fuse = FUSIONS[fusion['type']]
        self.fusion_options = fusion.get('kwargs', {})
        # DataParallel replicates buffers; each device must see every class.
        self.register_buffer('prototypes', None, persistent=False)

    def prepare_candidates(self, inputs, tokenize, runtime, batch_size):
        if batch_size < 1:
            raise ValueError('runtime.text_batch_size must be positive')
        prompts, templates = candidate_prompts(inputs)
        features = []
        for start in range(0, len(prompts), batch_size):
            batch = move_inputs(tokenize(prompts[start:start + batch_size]), runtime)
            features.append(encoded_features(self.encoder, self.branches['text'], batch))
        reduction = self.branches['text'].get('template_reduction', 'mean')
        expected = self.branches['text'].get('expected_templates')
        if expected is not None and templates != expected:
            raise ValueError(f'Expected {expected} texts per candidate, got {templates}')
        if reduction not in {'none', 'mean'}:
            raise ValueError(f'Unknown template reduction: {reduction}')
        self.prototypes = pool_templates(torch.cat(features), 1 if reduction == 'none' else templates)

    def forward(self, batch):
        features = encoded_features(self.encoder, self.branches['image'], batch)
        return self.fuse(self.encoder, features, self.prototypes, **self.fusion_options)


class DualBranchFeatureFusionLineage(ClassificationStages):
    @staticmethod
    def build_network(network, state, directory):
        if 'encoder' in network:
            encoder = build_module(network['encoder'], state, directory)
            return SharedEmbeddingFusion(encoder, network['branches'], network['fusion'])
        branches = {s['input']: build_module(s['encoder'], state, directory) for s in network['branches']}
        fields = {s['input']: s.get('feature_field') for s in network['branches']}
        return DualBackbone(branches, fields, network['fusion'], build_module(network['head'], state))

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record['components']
        if spec['checkpoint']['type'] == 'onnx':
            graphs = load_embedding_graphs(spec['checkpoint'], model_path, runtime)
            model = SharedEmbeddingFusion(graphs, **spec['network']).eval()
        else:
            model = load_model(spec, model_path, runtime, cls.build_network)
        module = model.module if isinstance(model, nn.DataParallel) else model
        if isinstance(module, SharedEmbeddingFusion):
            transform = build_image_transform(spec['preprocess']['image'], model_path, record['input'])
            tokenize = build_tokenizer(spec['preprocess']['text'], model_path)
            with runtime.inference_context():
                module.prepare_candidates(record['input'], tokenize, runtime,
                                          int(record.get('runtime', {}).get('text_batch_size', 64)))

            region_field = spec['preprocess'].get('region_field')

            def preprocess(images, regions=None):
                if (regions is None) != (region_field is None):
                    raise ValueError('The configured region input and sample bounding boxes must agree')
                batch = transform(images)
                if region_field:
                    batch[region_field] = project_regions(images, regions, batch['spatial_shapes'])
                return move_inputs(batch, runtime)
        else:
            preprocess = build_batch_preprocessor(spec, runtime)
        return cls(
            model=model,
            preprocess=preprocess,
            predict=cls.bind_forward(forward, runtime, spec['forward']),
            postprocess=build_postprocessor(spec['postprocess']),
        )

    def predict_batch(self, images, *, candidate_indices=None, regions=None):
        inputs = self.preprocess(images) if regions is None else self.preprocess(images, regions)
        output = self.predict(self.model, inputs)
        if candidate_indices is None:
            return self.postprocess(output)
        # Select in question order *before* any normalization or ranking. The
        # exported class_id now indexes the local options, not the global bank.
        results = []
        for scores, choices in zip(output, candidate_indices, strict=True):
            if not choices or any(type(i) is not int or not 0 <= i < len(scores) for i in choices):
                raise ValueError('Expected valid candidate indices for every sample')
            results.extend(self.postprocess(scores[choices].unsqueeze(0)))
        return results
