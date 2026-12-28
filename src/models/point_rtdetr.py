"""RT-DETRv2 point-supervised variant; optional stride-4 feature pyramid.

The native decoder's four-component references are internal attention geometry.
Only x/y deltas are learned by the point heads; reference extents are fixed to
the encoder anchor extents. No box extent target, GIoU, or IoU-aware loss.
"""
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from src.models.rtdetrv2 import load_pretrained, MODEL_ID


def point_set_loss(logits, points, labels):
    """Focal classification + normalized L1; independent Hungarian per image."""
    from scipy.optimize import linear_sum_assignment

    logits, points = logits.float(), points.float()
    target = torch.zeros_like(logits)
    loc = points.sum() * 0
    n = sum(len(x["class_labels"]) for x in labels)
    for b, lab in enumerate(labels):
        classes = lab["class_labels"].long()
        centres = lab["boxes"][:, :2].float()
        if not len(classes):
            continue
        with torch.no_grad():
            p = logits[b].sigmoid()
            neg = .75 * p.square() * -(1-p+1e-8).log()
            pos = .25 * (1-p).square() * -(p+1e-8).log()
            cost = 2 * (pos-neg)[:, classes] + 5 * torch.cdist(points[b], centres, p=1)
            i, j = linear_sum_assignment(cost.cpu().numpy())
            i = torch.as_tensor(i, device=points.device)
            j = torch.as_tensor(j, device=points.device)
        target[b, i, classes[j]] = 1
        loc = loc + F.l1_loss(points[b, i], centres[j], reduction="sum")
    prob = logits.sigmoid()
    pt = prob * target + (1-prob) * (1-target)
    alpha = .25 * target + .75 * (1-target)
    cls = (F.binary_cross_entropy_with_logits(logits, target, reduction="none")
           * alpha * (1-pt).square()).sum()
    return (2 * cls + 5 * loc) / max(n, 1)


class CentreDelta(nn.Module):
    """Keep pretrained x/y MLP; zero extent delta at every refinement."""
    def __init__(self, head):
        super().__init__()
        self.head = head
        last = head.layers[-1]
        if not isinstance(last, nn.Linear) or last.out_features != 4:
            raise RuntimeError("Unexpected RT-DETRv2 regression head")
        linear = nn.Linear(last.in_features, 2, bias=last.bias is not None)
        with torch.no_grad():
            linear.weight.copy_(last.weight[:2])
            if last.bias is not None:
                linear.bias.copy_(last.bias[:2])
        head.layers[-1] = linear

    def forward(self, x):
        xy = self.head(x)
        return torch.cat((xy, torch.zeros_like(xy)), dim=-1)


class Variant(nn.Module):
    def __init__(self, detector, point, heatmap=None):
        super().__init__()
        self.detector = detector
        self.config = detector.config
        self.point = point
        self.heatmap = heatmap
        if heatmap is not None:
            if not point:
                raise ValueError('Heatmap auxiliary supervision requires point mode')
            from src.models.centre_heatmap import CentreHeatmap
            stride = heatmap['stride']
            self.heatmap_level = list(self.config.feat_strides).index(stride)
            self.heatmap_head = CentreHeatmap(self.config.encoder_hidden_dim, stride)
        if point:
            detector.model.enc_bbox_head = CentreDelta(detector.model.enc_bbox_head)
            detector.bbox_embed = nn.ModuleList([CentreDelta(h) for h in detector.bbox_embed])
            detector.model.decoder.bbox_embed = detector.bbox_embed

    def forward(self, pixel_values, labels=None):
        if not self.point:
            return self.detector(pixel_values=pixel_values, labels=labels)
        out = self.detector(pixel_values=pixel_values, return_dict=True)
        points = out.intermediate_reference_points[..., :2]
        logits = out.intermediate_logits
        loss = None
        if labels is not None:
            losses = [point_set_loss(logits[:, i], points[:, i], labels)
                      for i in range(logits.shape[1])]
            enc = point_set_loss(out.enc_topk_logits, out.enc_topk_bboxes[..., :2], labels)
            loss = sum(losses) + enc
            if self.heatmap is not None:
                from src.models.centre_heatmap import centre_targets, heatmap_loss
                feature = out.encoder_last_hidden_state[self.heatmap_level]
                dense = self.heatmap_head(feature)
                if dense.shape[-2:] != pixel_values.shape[-2:]:
                    raise RuntimeError('Heatmap and input spatial dimensions differ')
                target = centre_targets(labels, *dense.shape[-2:], dense.device, self.heatmap['sigma'])
                loss = loss + self.heatmap['weight'] * heatmap_loss(dense, target)
        return SimpleNamespace(loss=loss, logits=logits[:, -1], points=points[:, -1])

    def save_pretrained(self, path, safe_serialization=True, state_dict=None):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(path)
        torch.save(state_dict if state_dict is not None else self.state_dict(), path / "variant.pt")
        (path / "variant.json").write_text(json.dumps({"point": self.point, "heatmap": self.heatmap}))


def expand_p2(config):
    config = copy.deepcopy(config)
    if list(config.feat_strides) != [8, 16, 32]:
        raise ValueError("Expected standard P3-P5 RT-DETRv2 config")
    bc = config.backbone_config
    if list(bc.out_indices) != [2, 3, 4]:
        raise ValueError(f"Unexpected ResNet output stages: {bc.out_indices}")
    bc.out_indices = [1, 2, 3, 4]
    config.encoder_in_channels = [bc.hidden_sizes[0]] + list(config.encoder_in_channels)
    config.feat_strides = [4, 8, 16, 32]
    config.encode_proj_layers = [i+1 for i in config.encode_proj_layers]
    config.decoder_in_channels = [config.decoder_in_channels[0]] + list(config.decoder_in_channels)
    config.num_feature_levels = 4
    config.decoder_n_levels = 4
    return config


def transfer_p2(old, new):
    """Copy compatible pretrained weights; align pyramid levels by stride.

    New P2 projection/fusion blocks and four-level attention sampling rows
    retain native initialization, rather than copying mismatched level rows.
    """
    source = old.state_dict()
    target = new.state_dict()
    copied = {}
    shifted = re.compile(r"^(model\.(?:encoder_input_proj|decoder_input_proj|encoder\.(?:pan_blocks|downsample_convs))\.)(\d+)(\..*)$")
    for key, value in target.items():
        match = shifted.match(key)
        src = key
        if match:
            idx = int(match[2])
            if idx == 0:
                continue
            src = match[1] + str(idx-1) + match[3]
        if src in source and source[src].shape == value.shape:
            copied[key] = source[src]
    new.load_state_dict(copied, strict=False)
    print(f"P2 transfer: {len(copied)}/{len(target)} state entries; new layers initialized", flush=True)
    if not any(k.startswith("model.backbone.") for k in copied):
        raise RuntimeError("No pretrained backbone weights transferred")


def build_variant(class_names, pretrained=MODEL_ID, *, imgsz=256, sdpa=False,
                  p2=False, point=False, heatmap=None):
    from transformers import RTDetrV2ForObjectDetection

    processor, base = load_pretrained(tuple(class_names), pretrained, imgsz=imgsz, sdpa=sdpa)
    if p2:
        config = expand_p2(base.config)
        detector = RTDetrV2ForObjectDetection(config)
        transfer_p2(base, detector)
    else:
        detector = base
    if point:
        # Native denoising targets are boxes; disable for the point experiment.
        detector.config.num_denoising = 0
        if hasattr(detector.model, "denoising_class_embed"):
            del detector.model.denoising_class_embed
    return processor, Variant(detector, point, heatmap)


def load_variant(path, device):
    from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection, RTDetrImageProcessor

    path = Path(path)
    config = RTDetrV2Config.from_pretrained(path)
    meta = json.loads((path / "variant.json").read_text())
    model = Variant(RTDetrV2ForObjectDetection(config), meta["point"], meta.get("heatmap"))
    model.load_state_dict(torch.load(path / "variant.pt", map_location="cpu", weights_only=True))
    return RTDetrImageProcessor.from_pretrained(path), model.to(device).eval()


def select_point_predictions(logits, points, exclusive=False, max_det=300):
    """Keep old flattened scores by default; optional one winning class per query."""
    probs = logits.float().sigmoid()
    if exclusive:
        scores, labels = probs.max(dim=-1)
        scores, query = scores.topk(min(max_det, scores.numel()))
        labels = labels[query]
    else:
        scores, idx = probs.flatten().topk(min(max_det, probs.numel()))
        labels = idx % probs.shape[-1]
        query = idx // probs.shape[-1]
    return points[query].float(), scores, labels


@torch.inference_mode()
def predict_variant(model, processor, path, device, exclusive=False):
    from PIL import Image

    with Image.open(path) as file:
        image = file.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    out = model(pixel_values=inputs["pixel_values"].to(device))
    if not model.point:
        rows = processor.post_process_object_detection(
            out, threshold=.001, target_sizes=torch.tensor([[image.height, image.width]], device=device))[0]
        return tuple(rows[k].cpu().numpy() for k in ("boxes", "scores", "labels"))
    points, scores, labels = select_point_predictions(out.logits[0], out.points[0], exclusive)
    points = points * torch.tensor([image.width, image.height], device=device)
    return points.cpu().numpy(), scores.cpu().numpy(), labels.cpu().numpy()
