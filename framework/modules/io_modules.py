"""
IO modules for pipeline.
Uses ops/io_utils.py and ops/image_utils.py for actual operations.
"""
import os
from typing import Any, Dict, List

from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops import append_jsonl, save_image


@register_module("SaveJsonl")
class SaveJsonlModule(BaseModule):
    def __init__(self, output_path: str, content_key: str = "_self", **kwargs: Any):
        self.output_path = output_path
        self.content_key = content_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        content = item if self.content_key == "_self" else item.get(self.content_key)
        if content is None:
            return item

        item["_jsonl_written"] = append_jsonl(self.output_path, content)
        return item


@register_module("SaveMultipleImages")
class SaveMultipleImagesModule(BaseModule):
    def __init__(
        self,
        output_dir: str,
        filename_template: str = "{base_name}_{suffix}.{ext}",
        save_configs: List[Dict[str, str]] = None,
        base_name_key: str = "base_name",
        **kwargs: Any,
    ):
        self.output_dir = output_dir
        self.filename_template = filename_template
        self.save_configs = save_configs or []
        self.base_name_key = base_name_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        base_name = item.get(self.base_name_key, "output")
        saved_paths = {}

        for cfg in self.save_configs:
            img_key = cfg.get("image_key")
            suffix = cfg.get("suffix", img_key)
            ext = cfg.get("ext", "png")

            img = item.get(img_key)
            if img is None:
                continue

            filename = self.filename_template.format(base_name=base_name, suffix=suffix, ext=ext)
            path = os.path.join(self.output_dir, filename)

            if save_image(path, img):
                saved_paths[img_key] = path

        item["_saved_paths"] = saved_paths
        return item
