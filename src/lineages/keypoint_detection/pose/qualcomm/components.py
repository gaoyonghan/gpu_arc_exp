"""Inference adapters for the uploaded LiteHRNet and MediaPipe PyTorch weights."""
import ast
import runpy

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.shufflenetv2 import channel_shuffle



class LitePose(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.keypoint_head = nn.Module()
        self.keypoint_head.final_layer = nn.Conv2d(40, 17, 1)

    def forward(self, images):
        return self.keypoint_head.final_layer(self.backbone(images)[0])


def load_lite(model_dir, source_dir):
    source = source_dir / "litehrnet.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    # The upstream backbone imports MMPose only for registration and weight
    # initialization. Evaluation supplies the checkpoint explicitly.
    for node in list(tree.body):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mmpose"):
            tree.body.remove(node)
        elif isinstance(node, ast.ClassDef) and node.name == "LiteHRNet":
            node.decorator_list = []
            node.body = [method for method in node.body
                         if not isinstance(method, ast.FunctionDef) or method.name != "init_weights"]
    namespace = dict(__file__=str(source), channel_shuffle=channel_shuffle)
    exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), namespace)
    config = runpy.run_path(str(source_dir / "litehrnet_18_coco_256x192.py"))
    backbone_cfg = dict(config["model"]["backbone"])
    backbone_cfg.pop("type")
    model = LitePose(namespace["LiteHRNet"](**backbone_cfg))
    checkpoint = torch.load(model_dir / "litehrnet_18_coco_256x192.pth",
                            map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()


class MediaPose(nn.Module):
    def __init__(self, landmark):
        super().__init__()
        self.landmark = landmark

    def forward(self, images):
        flags, landmarks, _ = self.landmark(images)
        return flags, landmarks[:, :25]


def load_media(model_dir):
    from .vendor.mediapipe.blazepose import BlazePose
    from .vendor.mediapipe.blazepose_landmark import BlazePoseLandmark
    landmark = BlazePoseLandmark()
    landmark.load_state_dict(torch.load(model_dir / "blazepose_landmark.pth",
                                        map_location="cpu", weights_only=True), strict=True)
    detector = BlazePose()
    detector.load_state_dict(torch.load(model_dir / "blazepose.pth",
                                        map_location="cpu", weights_only=True), strict=True)
    return MediaPose(landmark).eval(), detector.eval()


def crop_image(image, bbox, family):
    width, height = (192, 256) if family == "litehrnet" else (256, 256)
    x, y, box_width, box_height = bbox
    center_x, center_y = x + box_width / 2, y + box_height / 2
    ratio = width / height
    box_width = max(box_width, box_height * ratio) * 1.25
    box_height = box_width / ratio
    left, top = center_x - box_width / 2, center_y - box_height / 2
    matrix = np.array([[width / box_width, 0, -left * width / box_width],
                       [0, height / box_height, -top * height / box_height]], dtype=np.float32)
    pixels = cv2.warpAffine(np.asarray(image), matrix, (width, height), flags=cv2.INTER_LINEAR)
    pixels = pixels.astype(np.float32) / 255
    if family == "litehrnet":
        pixels = (pixels - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy()), (left, top, box_width, box_height)


def decode_lite(heatmaps, transforms):
    heatmaps = heatmaps.detach().cpu().numpy()
    batch, joints, height, width = heatmaps.shape
    flat = heatmaps.reshape(batch, joints, -1)
    indices = flat.argmax(axis=2)
    scores = flat.max(axis=2)
    points = np.stack((indices % width, indices // width), axis=-1).astype(np.float32)
    for i in range(batch):
        left, top, box_width, box_height = transforms[i]
        for j in range(joints):
            x, y = map(int, points[i, j])
            if 1 < x < width - 1 and 1 < y < height - 1:
                difference = np.array([heatmaps[i,j,y,x+1] - heatmaps[i,j,y,x-1],
                                       heatmaps[i,j,y+1,x] - heatmaps[i,j,y-1,x]])
                points[i,j] += np.sign(difference) * 0.25
        points[i,:,0] = points[i,:,0] * box_width / width + left
        points[i,:,1] = points[i,:,1] * box_height / height + top
    return points, scores, scores.mean(axis=1)


# First 13 COCO joints, nose through both hips. Qualcomm validates only
# the first 25 MediaPipe outputs, so knees and ankles have no mapping.
MEDIA_TO_COCO13 = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]


def decode_media(outputs, transforms):
    flags, landmarks = outputs
    points = landmarks[:, MEDIA_TO_COCO13, :2].detach().cpu().numpy().copy()
    flags = flags.detach().cpu().numpy()
    for i, transform in enumerate(transforms):
        left, top, width, height = transform[:4]
        if len(transform) == 5:
            inverse = transform[4]
            local = points[i] * 256
            points[i] = local @ inverse[:, :2].T + inverse[:, 2]
            points[i] /= 256
        points[i,:,0] = points[i,:,0] * width + left
        points[i,:,1] = points[i,:,1] * height + top
    # This model exposes one pose confidence. Preserve it as an instance
    # score and repeat it in the exchange format without inventing joint scores.
    scores = np.repeat(flags[:, None], 13, axis=1)
    return points, scores, flags


def rotated_media_rois(detector, landmark, raw_outputs, crops, transforms):
    raw_boxes, raw_scores = [t.detach().cpu() for t in raw_outputs]
    candidates = detector._tensors_to_detections(raw_boxes, raw_scores, detector.anchors.cpu())
    output_crops, output_transforms = [], []
    fallback = 0
    for rows, crop, transform in zip(candidates, crops, transforms):
        if len(rows) == 0:
            output_crops.append(crop)
            output_transforms.append(transform)
            fallback += 1
            continue
        detection = rows[rows[:, -1].argmax()].clone().unsqueeze(0)
        detection[:, :12] *= 256
        cx, cy, scale, angle = detector.detection2roi(detection)
        frame = (crop.permute(1,2,0).numpy() * 255).clip(0,255).astype(np.uint8)
        rois, affines, _ = landmark.extract_roi(frame, cx, cy, angle, scale)
        output_crops.append(rois[0].cpu())
        output_transforms.append((*transform, affines[0].cpu().numpy()))
    return torch.stack(output_crops), output_transforms, fallback
