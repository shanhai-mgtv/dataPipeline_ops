from typing import Any, Dict, Optional
from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops import filter_boxes_by_score, bgr_to_rgb


@register_module("PersonDetect")
class PersonDetectModule(BaseModule):
    """
    Why Module: Has state (mmdet model), requires lazy init for heavy model.
    """
    def __init__(
        self,
        det_config: Optional[str] = None,
        det_checkpoint: Optional[str] = None,
        device: str = "cuda",
        score_thr: float = 0.8,
        image_key: str = "image",
        output_key: str = "person_boxes",
        **kwargs: Any,
    ):
        self.det_config = det_config
        self.det_checkpoint = det_checkpoint
        self.device = device
        self.score_thr = score_thr
        self.image_key = image_key
        self.output_key = output_key

        self._model = None
        self._inited = False

    def _lazy_init(self):
        if self._inited:
            return

        if not self.det_config or not self.det_checkpoint:
            raise ValueError("det_config and det_checkpoint are required")

        try:
            from mmdet.apis import init_detector
            self._model = init_detector(self.det_config, self.det_checkpoint, device=self.device)
        except Exception as e:
            raise ImportError("mmdet is required for PersonDetectModule") from e

        self._inited = True

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.output_key] = []
            return item

        img = item.get(self.image_key)
        if img is None:
            item[self.output_key] = []
            return item

        self._lazy_init()

        try:
            from mmdet.apis import inference_detector
            result = inference_detector(self._model, img)
            boxes = filter_boxes_by_score(result, self.score_thr, label=0)
            item[self.output_key] = boxes
        except Exception as e:
            item[self.output_key] = []
            item["_detect_error"] = str(e)

        return item


@register_module("RetinaFaceDetect")
class RetinaFaceDetectModule(BaseModule):
    def __init__(self, crop_key: str = "crop", output_key: str = "faces", **kwargs: Any):
        self.crop_key = crop_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.output_key] = {}
            return item

        crop = item.get(self.crop_key)
        if crop is None:
            item[self.output_key] = {}
            return item

        try:
            import numpy as np
            from retinaface import RetinaFace

            arr = crop
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 255)).astype(np.uint8)

            if arr.ndim == 2:
                import cv2
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

            rgb = bgr_to_rgb(arr)
            rgb = np.ascontiguousarray(rgb)

            faces = RetinaFace.detect_faces(rgb)
            item[self.output_key] = faces or {}
        except Exception:
            item[self.output_key] = {}

        return item
