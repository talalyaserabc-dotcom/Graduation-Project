import os
import hashlib
import torch
import torch.nn as nn
from torchvision import models

# ── Dataset classes in training order ──────────────────────────────────────
CLASS_NAMES = ['Lung_Opacity', 'Normal', 'Viral Pneumonia']
NUM_CLASSES  = len(CLASS_NAMES)

# ── Model weights path (override with LUNGAI_MODEL_PATH) ────────────────────
_DEFAULT_WEIGHTS = os.path.join(
    os.path.dirname(__file__),
    '..',
    'best_best_efficientnet_super_official.pth',
)
MODEL_PATH = os.environ.get('LUNGAI_MODEL_PATH', '').strip() or _DEFAULT_WEIGHTS

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_model = None   # singleton


# ── Build architecture ──────────────────────────────────────────────────────
def _build_model() -> nn.Module:
    """Create EfficientNetV2-S with NUM_CLASSES output head."""
    net = models.efficientnet_v2_s(weights=None)
    in_features = net.classifier[1].in_features          # 1280
    net.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
    return net


# ── Load weights robustly ───────────────────────────────────────────────────
def _load_weights(net: nn.Module, checkpoint) -> nn.Module:
    """Handle state-dict saved in different formats."""
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            sd = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            sd = checkpoint['state_dict']
        else:
            sd = checkpoint                       # bare state-dict
        try:
            net.load_state_dict(sd, strict=True)
        except RuntimeError:
            net.load_state_dict(sd, strict=False)
    else:
        # full model object was saved
        net = checkpoint
    return net


def load_model() -> nn.Module:
    global _model
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            'Model weights not found at %s. Place best_best_efficientnet_super_official.pth '
            'in the project root (next to backend/) or set LUNGAI_MODEL_PATH.'
            % os.path.abspath(MODEL_PATH)
        )
    net = _build_model()
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    net = _load_weights(net, checkpoint)
    net.to(DEVICE)
    net.eval()
    _model = net
    # Lightweight fingerprint to confirm the exact weight file in runtime logs
    h = hashlib.sha256()
    with open(MODEL_PATH, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    fp = h.hexdigest()[:12]
    safe_path = os.path.abspath(MODEL_PATH).encode('ascii', 'replace').decode()
    print(f"[model] Weights: {safe_path}", flush=True)
    print(f"[model] Weights SHA256: {fp}...", flush=True)
    print(f"[model] Loaded EfficientNetV2-S on {DEVICE}", flush=True)
    return _model


def get_model() -> nn.Module:
    global _model
    if _model is None:
        load_model()
    return _model


# ── Inference ───────────────────────────────────────────────────────────────
def predict(tensor) -> list[dict]:
    """
    Run inference on a (1,3,384,384) tensor.
    Returns list of dicts sorted by confidence (descending):
        [{'class': str, 'confidence': float (0-100)}, ...]
    """
    net = get_model()
    tensor = tensor.to(DEVICE)

    with torch.no_grad():
        logits = net(tensor)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]

    results = [
        {'class': CLASS_NAMES[i], 'confidence': round(float(probs[i]) * 100, 2)}
        for i in range(NUM_CLASSES)
    ]
    results.sort(key=lambda x: x['confidence'], reverse=True)
    return results
