from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np


def extract_mask_region(img: Any, mask: Any) -> Optional[Dict[str, Any]]:
    if cv2 is None or img is None or mask is None:
        return None

    coords = cv2.findNonZero(mask)
    if coords is None:
        return None

    xx, yy, ww, hh = cv2.boundingRect(coords)

    return {
        "mask_bbox": mask[yy : yy + hh, xx : xx + ww],
        "img_bbox": img[yy : yy + hh, xx : xx + ww],
        "bg_only": cv2.bitwise_and(img, img, mask=cv2.bitwise_not(mask)),
        "human_full": cv2.bitwise_and(img, img, mask=mask),
        "bbox": (xx, yy, ww, hh),
    }


def create_mask_from_sam(predictor: Any, img_rgb: Any, box: Tuple[int, int, int, int]) -> Optional[Any]:
    if predictor is None or img_rgb is None or box is None:
        return None

    try:
        predictor.set_image(img_rgb)
        input_box = np.array([box], dtype=np.float32)
        masks, scores, logits = predictor.predict(
            point_coords=None, point_labels=None, box=input_box, multimask_output=False
        )
        return masks[0].astype(np.uint8) * 255
    except Exception:
        return None
