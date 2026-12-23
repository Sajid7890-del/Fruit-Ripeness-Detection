"""
preprocessing.py
-----------------
Image preprocessing utilities shared by training and inference code.

All image inputs (uploaded file, webcam frame, or dataset image) are routed
through `load_and_preprocess_image` so that training and inference always see
identically-processed tensors.
"""

import numpy as np
import cv2
from PIL import Image, UnidentifiedImageError

IMG_SIZE = (224, 224)  # Standard input size for MobileNetV2 / EfficientNetB0


class InvalidImageError(Exception):
    """Raised when an uploaded file is not a readable image."""
    pass


def read_image_from_bytes(file_bytes: bytes) -> np.ndarray:
    """
    Safely decode raw bytes (from st.file_uploader or webcam capture) into an
    RGB numpy array. Raises InvalidImageError on corrupt / unsupported files.
    """
    try:
        image = Image.open(io_bytes(file_bytes))
        image = image.convert("RGB")
        return np.array(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "The uploaded file could not be read as an image. "
            "Please upload a valid JPG/PNG file."
        ) from exc


def io_bytes(file_bytes: bytes):
    import io
    return io.BytesIO(file_bytes)


def preprocess_for_model(image_array: np.ndarray, target_size=IMG_SIZE) -> np.ndarray:
    """
    Resize + scale an RGB image array for model inference.
    Returns a (1, H, W, 3) float32 batch, normalized to [0, 1].
    """
    if image_array is None or image_array.size == 0:
        raise InvalidImageError("Empty image received.")

    img = cv2.resize(image_array, target_size, interpolation=cv2.INTER_AREA)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def basic_quality_check(image_array: np.ndarray) -> (bool, str):
    """
    Lightweight sanity checks to catch obviously invalid / low-quality images
    before running inference (blank, near-black, near-white, tiny images).
    Returns (is_ok, message).
    """
    h, w = image_array.shape[:2]
    if h < 50 or w < 50:
        return False, "Image resolution too small. Please upload a clearer image."

    mean_intensity = image_array.mean()
    if mean_intensity < 8:
        return False, "Image appears almost completely black. Please retake the photo."
    if mean_intensity > 247:
        return False, "Image appears almost completely white/overexposed."

    std_intensity = image_array.std()
    if std_intensity < 3:
        return False, "Image appears blank / lacks detail. Please upload a clearer photo."

    return True, "OK"


def draw_prediction_overlay(image_array: np.ndarray, fruit: str, ripeness: str,
                              confidence: float) -> np.ndarray:
    """
    Draws a label banner on a copy of the image for display purposes.
    """
    img = image_array.copy()
    h, w = img.shape[:2]
    label = f"{fruit} - {ripeness} ({confidence:.1f}%)"

    color_map = {
        "Unripe": (34, 139, 34),
        "Ripe": (255, 165, 0),
        "Overripe": (178, 34, 34),
    }
    color = color_map.get(ripeness, (30, 30, 30))

    font_scale = max(0.6, w / 800)
    thickness = max(1, int(w / 500))
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

    cv2.rectangle(img, (0, 0), (min(w, text_w + 20), text_h + 20), color, -1)
    cv2.putText(img, label, (10, text_h + 10), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return img
