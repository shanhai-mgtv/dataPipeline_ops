"""
Mask processing modules.
Uses ops/mask_utils.py for mask operations.
"""
from typing import Any, Dict, Optional

from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops import create_mask_from_sam, extract_mask_region, bgr_to_rgb


@register_module("GroundingMask")
class GroundingMaskModule(BaseModule):
    """
    Why Module: Has state (SAM predictor), requires lazy init for heavy model.
    """
    def __init__(
        self,
        sam_cfg: Optional[str] = None,
        sam_ckpt: Optional[str] = None,
        image_key: str = "image",
        box_key: str = "current_box",
        output_key: str = "mask_full",
        **kwargs: Any,
    ):
        self.sam_cfg = sam_cfg
        self.sam_ckpt = sam_ckpt
        self.image_key = image_key
        self.box_key = box_key
        self.output_key = output_key

        self._predictor = None
        self._inited = False

    def _lazy_init(self):
        if self._inited:
            return

        if not self.sam_cfg or not self.sam_ckpt:
            self._predictor = None
            self._inited = True
            return

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            sam_model = build_sam2(self.sam_cfg, self.sam_ckpt)
            self._predictor = SAM2ImagePredictor(sam_model)
        except Exception:
            self._predictor = None

        self._inited = True

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.output_key] = None
            return item

        self._lazy_init()

        if self._predictor is None:
            item[self.output_key] = None
            return item

        img = item.get(self.image_key)
        box = item.get(self.box_key)

        if img is None or box is None:
            item[self.output_key] = None
            return item

        img_rgb = bgr_to_rgb(img)
        mask = create_mask_from_sam(self._predictor, img_rgb, tuple(box))
        item[self.output_key] = mask
        return item


@register_module("ExtractMaskRegion")
class ExtractMaskRegionModule(BaseModule):
    def __init__(
        self,
        image_key: str = "image",
        mask_key: str = "mask_full",
        output_prefix: str = "",
        **kwargs: Any,
    ):
        self.image_key = image_key
        self.mask_key = mask_key
        self.output_prefix = output_prefix

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        img = item.get(self.image_key)
        mask = item.get(self.mask_key)

        result = extract_mask_region(img, mask)
        if result is None:
            item["_skip"] = True
            return item

        prefix = self.output_prefix
        item[f"{prefix}mask_bbox"] = result["mask_bbox"]
        item[f"{prefix}img_bbox"] = result["img_bbox"]
        item[f"{prefix}bg_only"] = result["bg_only"]
        item[f"{prefix}human_full"] = result["human_full"]

        return item
