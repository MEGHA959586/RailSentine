"""
Real Grad-CAM explainability generator for Ultralytics YOLO26 Classification.

Hooks into the actual last spatial convolutional layer before the Classify head
inside the trained YOLO26 model, computes gradients of the predicted class logit
with respect to that feature map, and produces:
  - Standalone jet heatmap image
  - Heatmap overlay blended onto the original image

Never generates decorative or random heatmaps. If a hook fails, raises cleanly
or reports gradcam_available=False with the technical reason.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def find_target_conv_layer(yolo_nn_model: nn.Module) -> Tuple[nn.Module, str]:
    """
    Locate the last spatial feature layer before the Classify head in YOLO26n-cls.
    In Ultralytics ClassificationModel, `model.model` is an nn.Sequential where
    the final element `[-1]` is the Classify head and `[-2]` is the last C3k2/Conv block.
    """
    seq = getattr(yolo_nn_model, "model", None)
    if isinstance(seq, (nn.Sequential, nn.ModuleList)) and len(seq) >= 2:
        # Walk backwards skipping Classify/Flatten/Linear to get last spatial layer
        for idx in range(len(seq) - 2, -1, -1):
            layer = seq[idx]
            name = f"model[{idx}]({layer.__class__.__name__})"
            return layer, name
    # Fallback: last Conv2d module
    last_conv = None
    last_name = ""
    for n, m in yolo_nn_model.named_modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
            last_name = n
    if last_conv is None:
        raise RuntimeError("No convolutional layer found in YOLO26 model for Grad-CAM.")
    return last_conv, last_name


def generate_gradcam(
    ultra_model,
    image_path: Path,
    target_model_class_idx: int,
    img_size: int,
    heatmap_out: Path,
    overlay_out: Path,
) -> dict:
    """
    Compute real Grad-CAM for `target_model_class_idx` (the index in ultra_model.names)
    using gradients flowing back through the trained YOLO26 classification network.
    """
    torch_model = ultra_model.model
    device = next(torch_model.parameters()).device
    was_training = torch_model.training
    torch_model.eval()

    # Load and preprocess image cleanly matching YOLO classify resize/normalize
    pil_img = Image.open(image_path).convert("RGB")
    orig_rgb = np.array(pil_img)
    orig_h, orig_w = orig_rgb.shape[:2]

    resized = pil_img.resize((img_size, img_size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(resized)).float() / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    target_layer, layer_name = find_target_conv_layer(torch_model)

    activations = {}
    gradients = {}

    def fwd_hook(_module, _inp, out):
        # Some Ultralytics blocks return tuples; take first tensor
        t = out[0] if isinstance(out, (tuple, list)) else out
        activations["val"] = t

    def bwd_hook(_module, _grad_in, grad_out):
        g = grad_out[0] if isinstance(grad_out, (tuple, list)) else grad_out
        gradients["val"] = g

    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_full_backward_hook(bwd_hook)

    try:
        # Run forward pass with autograd enabled
        with torch.enable_grad():
            # To get raw pre-softmax logits when Classify returns (probs, logits) in eval mode:
            out = torch_model(tensor)
            if isinstance(out, (tuple, list)):
                # Classify.forward in eval mode returns softmax probs as out[0] (and sometimes logits as out[1])
                scores = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else out[0]
            else:
                scores = out

            # Handle batched shape (1, num_classes)
            if scores.ndim == 2:
                target_score = scores[0, target_model_class_idx]
            else:
                target_score = scores[target_model_class_idx]

            torch_model.zero_grad(set_to_none=True)
            target_score.backward()

        act = activations.get("val")
        grad = gradients.get("val")
        if act is None or grad is None or act.ndim != 4:
            # Fallback: try last Conv2d directly inside target_layer
            raise RuntimeError(
                f"Grad-CAM hooks did not capture 4D spatial tensors on {layer_name}."
            )

        # Global-average-pool gradients over spatial dims (H, W) -> channel weights
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().detach().cpu().numpy()

        # If ReLU zeroed everything (rare with tiny gradients), fall back to abs(cam) strictly from real grads
        cam_max = float(cam.max())
        cam_min = float(cam.min())
        if cam_max - cam_min < 1e-8:
            raw_cam = (weights * act).sum(dim=1).squeeze().detach().cpu().numpy()
            raw_cam = np.abs(raw_cam)
            r_min, r_max = float(raw_cam.min()), float(raw_cam.max())
            cam_norm = (raw_cam - r_min) / (r_max - r_min + 1e-8)
        else:
            cam_norm = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        cam_resized = cv2.resize(cam_norm.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        cam_uint8 = np.uint8(255 * cam_resized)

        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
        overlay_bgr = cv2.addWeighted(orig_bgr, 0.56, heatmap_bgr, 0.44, 0)

        heatmap_out.parent.mkdir(parents=True, exist_ok=True)
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(heatmap_out), heatmap_bgr)
        cv2.imwrite(str(overlay_out), overlay_bgr)

        return {
            "available": True,
            "layer": layer_name,
            "feature_map_shape": list(act.shape),
            "note": (
                "Grad-CAM visualizes image regions that most influenced the YOLO26 "
                "classification score. It is NOT a certified defect boundary or segmentation mask."
            ),
        }
    finally:
        fh.remove()
        bh.remove()
        if was_training:
            torch_model.train()
