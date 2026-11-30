import io
import numpy as np
from PIL import Image
from torchvision import transforms

# Standard ImageNet normalization (used in pre-trained models)
TRANSFORM = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _colorfulness_score(pil_img: Image.Image) -> float:
    """
    Rough colorfulness metric — chest X-rays are almost grayscale, while
    natural photos (cars, ID cards, people, etc.) have high color variation.
    Returns a single scalar; higher = more colorful.
    """
    arr = np.asarray(pil_img).astype('float32')
    if arr.ndim != 3 or arr.shape[2] != 3:
        return 0.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    return float(np.mean(rg) + np.mean(yb)) / 255.0


def is_probably_chest_xray(pil_img: Image.Image) -> bool:
    """
    Heuristic gate: returns False for images that are likely NOT chest X-rays.
    Based primarily on low colorfulness — true chest X-rays are nearly gray.
    """
    score = _colorfulness_score(pil_img)
    # Empirical threshold: raw X-rays are usually < 0.08; natural photos much higher
    return score < 0.08


def should_flag_as_non_chest_xray(pil_img: Image.Image, predictions: list) -> tuple[bool, dict]:
    """
    Whether the UI should show \"not a chest X-ray\" / out-of-domain treatment.

    Raw X-rays are near-grayscale. Windowing / CLAHE / false-color LUTs fail that
    test but are still valid studies — we only flag \"not X-ray\" when the image is
    colorful AND the 3-class head is essentially guessing (~uniform softmax).
    """
    colorful = _colorfulness_score(pil_img)
    debug: dict = {
        'colorfulness': round(colorful, 4),
    }

    if not predictions:
        debug['reason'] = 'no_predictions'
        return True, debug

    top = predictions[0]
    top_c = float(top['confidence'])
    second_c = float(predictions[1]['confidence']) if len(predictions) > 1 else 0.0
    margin = top_c - second_c
    debug['top_class'] = top['class']
    debug['top_confidence'] = top_c
    debug['margin_vs_second'] = round(margin, 2)

    # Strong model signal on a chromatic image → likely false-color / windowed CXR, not a selfie.
    # Without this, colorfulness > HIGH_CHROMA_REJECT alone caused review_required + 99% softmax (user confusion).
    HIGH_CHROMA_REJECT = 0.18
    STRONG_TOP = 70.0
    STRONG_MARGIN = 12.0
    if colorful > HIGH_CHROMA_REJECT:
        if top_c >= STRONG_TOP and margin >= STRONG_MARGIN:
            debug['reason'] = 'high_chroma_but_cxr_high_conf'
            return False, debug
        debug['reason'] = 'high_colorfulness_natural_image'
        return True, debug

    # Near-uniform distribution on a somewhat colorful image
    if colorful > 0.08 and top_c < 38.0:
        debug['reason'] = 'moderate_color_no_signal'
        return True, debug

    debug['reason'] = 'low_chroma_or_high_signal'
    return False, debug


def preprocess_image(image_bytes: bytes):
    """
    Convert raw image bytes → (tensor, PIL Image).
    Returns:
        tensor: shape (1, 3, 384, 384) ready for model input
        pil_img: RGB PIL Image (original, unsized) for Grad-CAM overlay
    """
    pil_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = TRANSFORM(pil_img).unsqueeze(0)  # add batch dim
    return tensor, pil_img
