"""
Transform modules for pipeline.
Uses ops/image_utils.py for image conversion.
"""
from typing import Any, Dict, Optional

from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops import to_pil


@register_module("BgRemove")
class BgRemoveModule(BaseModule):
    """
    Why Module: Has state (BEN model), requires lazy init for heavy model.
    """
    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: str = "cuda",
        image_key: str = "img_bbox",
        output_key: str = "bg_rm_pil",
        **kwargs: Any,
    ):
        self.checkpoint = checkpoint
        self.device = device
        self.image_key = image_key
        self.output_key = output_key

        self._model = None
        self._inited = False

    def _lazy_init(self):
        if self._inited:
            return

        if not self.checkpoint:
            self._model = None
            self._inited = True
            return

        try:
            from third_part.toolsbg.BNE2 import BEN_Base

            m = BEN_Base().to(self.device).eval()
            m.loadcheckpoints(self.checkpoint)
            self._model = m
        except Exception:
            self._model = None

        self._inited = True

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.output_key] = None
            return item

        self._lazy_init()

        if self._model is None:
            item[self.output_key] = None
            return item

        img = item.get(self.image_key)
        pil_obj = to_pil(img)
        if pil_obj is None:
            item[self.output_key] = None
            return item

        try:
            import torch
            with torch.no_grad():
                out = self._model.inference(pil_obj)
            item[self.output_key] = out
        except Exception:
            item[self.output_key] = None

        return item


@register_module("LBMTransform")
class LBMTransformModule(BaseModule):
    """
    Why Module: Has state (LBM model), requires lazy init for heavy model.
    """
    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: str = "cuda",
        image_key: str = "img_bbox",
        output_key: str = "lbm_result",
        **kwargs: Any,
    ):
        self.model_dir = model_dir
        self.device = device
        self.image_key = image_key
        self.output_key = output_key

        self._model = None
        self._inited = False

    def _lazy_init(self):
        if self._inited:
            return

        if not self.model_dir:
            self._model = None
            self._inited = True
            return

        try:
            import torch
            from third_part.lbm.src.lbm.inference import get_model

            self._model = get_model(
                self.model_dir,
                torch_dtype=getattr(torch, "bfloat16", None),
                device=self.device,
            )
        except Exception:
            self._model = None

        self._inited = True

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.output_key] = None
            return item

        self._lazy_init()

        if self._model is None:
            item[self.output_key] = None
            return item

        img = item.get(self.image_key)
        pil_obj = to_pil(img)
        if pil_obj is None:
            item[self.output_key] = None
            return item

        try:
            import numpy as np
            import torch
            from third_part.lbm.src.lbm.inference import evaluate

            with torch.no_grad():
                result_pil = evaluate(self._model, pil_obj, num_sampling_steps=1)

            item[self.output_key] = np.array(result_pil)
        except Exception:
            item[self.output_key] = None

        return item
