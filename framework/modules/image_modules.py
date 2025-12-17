"""
Image processing modules.
All modules use ops/image_utils.py for actual operations.
"""
from typing import Any, Dict

from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops import load_image, save_image, crop_box, check_resolution, get_image_size


@register_module("ImageLoad")
class ImageLoadModule(BaseModule):
    def __init__(self, image_key: str = "image_path", output_key: str = "image", **kwargs: Any):
        self.image_key = image_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        path = item.get(self.image_key)
        img = load_image(path)
        item[self.output_key] = img
        if img is None:
            item["_skip"] = True
        return item


@register_module("ResolutionFilter")
class ResolutionFilterModule(BaseModule):
    def __init__(self, min_height: int = 1000, min_width: int = 1000, image_key: str = "image", **kwargs: Any):
        self.min_height = min_height
        self.min_width = min_width
        self.image_key = image_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        img = item.get(self.image_key)
        if not check_resolution(img, self.min_height, self.min_width):
            h, w = get_image_size(img)
            item["_skip"] = True
            item["_skip_reason"] = f"resolution too small: {w}x{h}"
        return item


@register_module("CropBox")
class CropBoxModule(BaseModule):
    def __init__(self, image_key: str = "image", box_key: str = "current_box", output_key: str = "crop", **kwargs: Any):
        self.image_key = image_key
        self.box_key = box_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        img = item.get(self.image_key)
        box = item.get(self.box_key)
        item[self.output_key] = crop_box(img, box)
        return item


@register_module("SaveImage")
class SaveImageModule(BaseModule):
    def __init__(self, image_key: str = "image", path_key: str = "save_path", **kwargs: Any):
        self.image_key = image_key
        self.path_key = path_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        img = item.get(self.image_key)
        path = item.get(self.path_key)
        item["_saved"] = save_image(path, img)
        return item
