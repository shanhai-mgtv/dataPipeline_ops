"""
Filter modules for pipeline.
Uses ops/box_utils.py for box-related operations.
"""
from typing import Any, Dict

from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops import max_box_area_ratio, get_image_size


@register_module("PersonCountFilter")
class PersonCountFilterModule(BaseModule):
    def __init__(self, min_count: int = 1, max_count: int = 3, boxes_key: str = "person_boxes", **kwargs: Any):
        self.min_count = min_count
        self.max_count = max_count
        self.boxes_key = boxes_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        boxes = item.get(self.boxes_key, [])
        count = len(boxes)

        if not (self.min_count <= count <= self.max_count):
            item["_skip"] = True
            item["_skip_reason"] = f"person count {count} not in [{self.min_count}, {self.max_count}]"

        return item


@register_module("PersonAreaFilter")
class PersonAreaFilterModule(BaseModule):
    def __init__(
        self,
        max_area_ratio: float = 0.4,
        boxes_key: str = "person_boxes",
        image_key: str = "image",
        **kwargs: Any,
    ):
        self.max_area_ratio = max_area_ratio
        self.boxes_key = boxes_key
        self.image_key = image_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        img = item.get(self.image_key)
        boxes = item.get(self.boxes_key, [])

        if img is None or not boxes:
            return item

        h, w = get_image_size(img)
        if h <= 0 or w <= 0:
            item["_skip"] = True
            return item

        ratio = max_box_area_ratio(boxes, w, h)
        if ratio > self.max_area_ratio:
            item["_skip"] = True
            item["_skip_reason"] = f"max box area ratio {ratio:.2f} > {self.max_area_ratio}"

        return item


@register_module("FaceCountFilter")
class FaceCountFilterModule(BaseModule):
    def __init__(
        self,
        expected_count: int = 1,
        min_score: float = 0.5,
        faces_key: str = "faces",
        **kwargs: Any,
    ):
        self.expected_count = expected_count
        self.min_score = min_score
        self.faces_key = faces_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        faces = item.get(self.faces_key, {})
        valid_faces = {k: v for k, v in faces.items() if v.get("score", 0) >= self.min_score}

        if len(valid_faces) != self.expected_count:
            item["_skip"] = True
            item["_skip_reason"] = f"valid face count {len(valid_faces)} != {self.expected_count}"

        item["valid_faces"] = valid_faces
        return item
