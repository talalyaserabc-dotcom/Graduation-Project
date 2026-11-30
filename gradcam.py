import io
import base64
import numpy as np
import cv2
from PIL import Image
import torch

from model import get_model, DEVICE


def generate_gradcam(tensor, pil_img, class_idx: int | None = None) -> str:
    """
    Produce a Grad-CAM overlay and return it as a base64-encoded PNG string.

    Args:
        tensor   : preprocessed image tensor (1,3,384,384)
        pil_img  : original PIL Image (any size) for blending
        class_idx: which class to highlight (None → argmax / top prediction)

    Returns:
        base64-encoded PNG string (data ready for <img src="data:image/png;base64,...">)
    """
    net = get_model()

    # ── Capture activations and gradients via hooks ─────────────────────────
    activations: list = []
    gradients:   list = []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_out):
        gradients.append(grad_out[0].detach())

    # Target: last block inside model.features
    target_layer = net.features[-1]
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    # ── Forward pass ────────────────────────────────────────────────────────
    t = tensor.to(DEVICE).requires_grad_(True)
    net.zero_grad()
    logits = net(t)

    if class_idx is None:
        class_idx = int(logits.argmax(dim=1).item())

    # ── Backward pass for the chosen class ──────────────────────────────────
    score = logits[0, class_idx]
    score.backward()

    h_fwd.remove()
    h_bwd.remove()

    # ── Compute weighted activation map ────────────────────────────────────
    acts  = activations[0].cpu().numpy()[0]   # (C, H, W)
    grads = gradients[0].cpu().numpy()[0]     # (C, H, W)

    weights = grads.mean(axis=(1, 2))         # (C,)
    cam = np.einsum('c,chw->hw', weights, acts)
    cam = np.maximum(cam, 0)                  # ReLU

    # Normalise to [0, 1]
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    # ── Build colourmap overlay ─────────────────────────────────────────────
    cam_uint8  = np.uint8(255 * cam)
    cam_resized = cv2.resize(cam_uint8, (384, 384), interpolation=cv2.INTER_LINEAR)
    heatmap_bgr = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend with resized original
    orig_resized = np.array(pil_img.resize((384, 384)).convert('RGB'))
    overlay = np.uint8(0.55 * orig_resized + 0.45 * heatmap_rgb)

    # ── Encode to base64 PNG ────────────────────────────────────────────────
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format='PNG')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')
