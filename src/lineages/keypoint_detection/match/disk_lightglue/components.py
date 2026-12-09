import torch
from transformers import PretrainedConfig, PreTrainedModel, AutoConfig, AutoModelForKeypointDetection
from transformers import LightGlueConfig, LightGlueForKeypointMatching
from kornia.feature import DISK


class DiskConfig(PretrainedConfig):
    model_type = "disk"

    def __init__(self, descriptor_decoder_dim=128, **kwargs):
        kwargs.pop("auto_map", None)
        super().__init__(**kwargs)
        self.descriptor_decoder_dim = descriptor_decoder_dim


class DiskModel(PreTrainedModel):
    config_class = DiskConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = DISK(desc_dim=config.descriptor_decoder_dim)


AutoConfig.register("disk", DiskConfig, exist_ok=True)
AutoModelForKeypointDetection.register(DiskConfig, DiskModel, exist_ok=True)


def load_model(path, backend, network):
    from .lightglue_musa import configure_disk, configure_lightglue

    configure_lightglue(backend.device)
    if network["type"] == "disk_lightglue":
        configure_disk(backend.device)
    config = LightGlueConfig.from_pretrained(path,
                                             local_files_only=True,
                                             trust_remote_code=False)
    config.trust_remote_code = False
    config.depth_confidence = network["depth_confidence"]
    config.width_confidence = network["width_confidence"]
    model, info = LightGlueForKeypointMatching.from_pretrained(
        path,
        config=config,
        local_files_only=True,
        attn_implementation=network["attention"],
        output_loading_info=True)
    bad = {k: v for k, v in info.items() if v}
    if bad:
        raise RuntimeError(f"Weight loading was not exact: {bad}")
    model = backend.prepare_model(model.eval())
    return model, info


def extract(model, image, max_keypoints):
    return model.keypoint_detector.model(image,
                                         n=max_keypoints,
                                         window_size=5,
                                         score_threshold=0.0,
                                         pad_if_not_divisible=True)[0]


def match(model, f0, f1, shape0, shape1):
    n0, n1 = len(f0.keypoints), len(f1.keypoints)
    n = max(n0, n1)
    if min(n0, n1) == 0:
        return torch.empty((0, 2),
                           dtype=torch.long,
                           device=f0.keypoints.device), f0.keypoints.new_empty(
                               (0, ))
    kp = f0.keypoints.new_zeros((1, 2, n, 2))
    desc = f0.descriptors.new_zeros((1, 2, n, f0.descriptors.shape[-1]))
    mask = torch.zeros((1, 2, n), dtype=torch.bool, device=kp.device)
    for i, (f, shape) in enumerate(((f0, shape0), (f1, shape1))):
        h, w = shape
        count = len(f.keypoints)
        # Virtual 2x2 coordinates cause HF normalization to return each
        # image's own normalized pixel coordinates, even with unequal sizes.
        size = f.keypoints.new_tensor([w, h])
        kp[0, i, :count] = (f.keypoints - size / 2) / (max(w, h) / 2) + 1
        desc[0, i, :count] = f.descriptors
        mask[0, i, :count] = True
    result = model._match_image_pair(kp, desc, 2, 2, mask=mask)
    indices, scores = result[0][0, :n0], result[1][0, :n0]
    valid = (indices >= 0) & (indices < n1)
    src = torch.arange(n0, device=kp.device)[valid]
    return torch.stack((src, indices[valid]), dim=-1), scores[valid]
