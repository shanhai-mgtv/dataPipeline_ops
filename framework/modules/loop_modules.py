from typing import Any, Dict, List, Sequence

from framework.modules.base import BaseModule
from framework.modules.registry import register_module, create_module


@register_module("ForEach")
class ForEachModule(BaseModule):
    def __init__(
        self,
        list_key: str,
        item_key: str,
        sub_modules: List[Dict[str, Any]],
        results_key: str = "loop_results",
        pass_through_keys: List[str] = None,
        **kwargs: Any,
    ):
        self.list_key = list_key
        self.item_key = item_key
        self.results_key = results_key
        self.pass_through_keys = pass_through_keys or []

        self.sub_modules: List[BaseModule] = []
        for m_cfg in sub_modules:
            self.sub_modules.append(create_module(m_cfg))

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.results_key] = []
            return item

        items_list = item.get(self.list_key, [])
        if not items_list:
            item[self.results_key] = []
            return item

        results = []

        for idx, loop_item in enumerate(items_list):
            sub_item: Dict[str, Any] = {self.item_key: loop_item, "_loop_index": idx}

            for key in self.pass_through_keys:
                if key in item:
                    sub_item[key] = item[key]

            for m in self.sub_modules:
                sub_item = m(sub_item)

            if not sub_item.get("_skip"):
                results.append(sub_item)

        item[self.results_key] = results
        return item


@register_module("ForEachBox")
class ForEachBoxModule(BaseModule):
    def __init__(
        self,
        boxes_key: str = "person_boxes",
        sub_modules: List[Dict[str, Any]] = None,
        results_key: str = "person_results",
        image_key: str = "image",
        **kwargs: Any,
    ):
        self.boxes_key = boxes_key
        self.results_key = results_key
        self.image_key = image_key

        self.sub_modules: List[BaseModule] = []
        if sub_modules:
            for m_cfg in sub_modules:
                self.sub_modules.append(create_module(m_cfg))

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            item[self.results_key] = []
            return item

        boxes = item.get(self.boxes_key, [])
        image = item.get(self.image_key)

        if not boxes:
            item[self.results_key] = []
            return item

        results = []

        for idx, box in enumerate(boxes):
            sub_item: Dict[str, Any] = {
                "current_box": box,
                "_loop_index": idx,
                self.image_key: image,
            }

            for m in self.sub_modules:
                sub_item = m(sub_item)

            if not sub_item.get("_skip"):
                result_entry = {
                    "box": box,
                    "index": idx,
                }
                for k, v in sub_item.items():
                    if not k.startswith("_") and k not in (self.image_key, "current_box"):
                        result_entry[k] = v
                results.append(result_entry)

        item[self.results_key] = results
        return item
