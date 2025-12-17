import os
from typing import Any, Optional, Tuple
import cv2
import numpy as np
from PIL import Image

def load_image(path: str) -> Optional[Any]:
    if cv2 is None or not path or not os.path.exists(path):
        return None
    return cv2.imread(path)


def save_image(path: str, img: Any) -> bool:
    if img is None or not path:
        return False

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if Image is not None and isinstance(img, Image.Image):
        img.save(path)
        return True

    if cv2 is not None:
        try:
            cv2.imwrite(path, img)
            return True
        except Exception:
            return False

    return False


def crop_box(img: Any, box: Tuple[int, int, int, int]) -> Optional[Any]:
    if img is None or box is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = img[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def check_resolution(img: Any, min_height: int, min_width: int) -> bool:
    if img is None:
        return False
    h, w = img.shape[:2]
    return h >= min_height and w >= min_width


def get_image_size(img: Any) -> Tuple[int, int]:
    if img is None:
        return (0, 0)
    h, w = img.shape[:2]
    return (h, w)


def bgr_to_rgb(img: Any) -> Any:
    if cv2 is None or img is None:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(img: Any) -> Any:
    if cv2 is None or img is None:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def to_pil(img: Any) -> Optional[Any]:
    if Image is None or img is None:
        return None
    if isinstance(img, Image.Image):
        return img
    if cv2 is not None:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    return None
