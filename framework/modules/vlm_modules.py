"""
VLM (Vision-Language Model) Modules for caption pipeline.

Why these are Modules (not ops):
- QwenVLModule: Has state (model, processor), requires lazy init, heavy GPU resources
- VLMGenerateModule: Requires model state from upstream module

Stateless operations like building placeholders are in ops/vlm_utils.py
"""
from typing import Any, Dict, Optional

from framework.modules.base import BaseModule
from framework.modules.registry import register_module


@register_module("QwenVLLoader")
class QwenVLLoaderModule(BaseModule):
    """
    Loads Qwen VL model and processor with lazy init.
    
    Why Module: 
    - Has heavy state (model + processor)
    - Needs lazy init to avoid loading in main process
    - GPU resources need to be managed per-process
    """
    
    def __init__(
        self,
        model_id: str,
        min_pixels: int = 16 * 28 * 28,
        max_pixels: int = 20480 * 28 * 28,
        device_map: str = "auto",
        output_processor_key: str = "processor",
        output_model_key: str = "model",
        **kwargs: Any,
    ):
        self.model_id = model_id
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.device_map = device_map
        self.output_processor_key = output_processor_key
        self.output_model_key = output_model_key
        
        self._processor = None
        self._model = None
        self._loaded = False

    def _lazy_init(self):
        if self._loaded:
            return
        
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as e:
            raise ImportError("transformers and torch are required") from e
        
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels
        )
        
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map=self.device_map,
            attn_implementation="flash_attention_2"
        )
        
        self._loaded = True

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        self._lazy_init()
        item[self.output_processor_key] = self._processor
        item[self.output_model_key] = self._model
        return item


@register_module("BuildPlaceholders")
class BuildPlaceholdersModule(BaseModule):
    """
    Builds placeholders from input/output images.
    
    Why Module (not pure ops function):
    - Needs to be part of Pipeline chain with consistent interface
    - Wraps stateless ops function for Pipeline compatibility
    """
    
    def __init__(
        self,
        input_images_key: str = "input_images",
        output_image_key: str = "output_image",
        placeholders_key: str = "placeholders",
        **kwargs: Any,
    ):
        self.input_images_key = input_images_key
        self.output_image_key = output_image_key
        self.placeholders_key = placeholders_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        from framework.ops.vlm_utils import parse_input_images, build_placeholders
        
        raw_input = item.get(self.input_images_key) or item.get("body") or item.get("face")
        input_images = parse_input_images(raw_input)
        target_image = item.get(self.output_image_key) or item.get("orig_img")
        
        placeholders = build_placeholders(input_images, target_image)
        
        item[self.placeholders_key] = placeholders
        item["input_images_list"] = input_images
        item["orig_img_path"] = target_image
        
        return item


@register_module("PrepareVisionInputs")
class PrepareVisionInputsModule(BaseModule):
    """
    Prepares vision inputs using processor from item.
    
    Why Module:
    - Depends on processor state from upstream QwenVLLoaderModule
    - Part of Pipeline chain
    """
    
    def __init__(
        self,
        processor_key: str = "processor",
        placeholders_key: str = "placeholders",
        question_key: str = "question_text",
        device: str = "cuda",
        inputs_key: str = "inputs",
        **kwargs: Any,
    ):
        self.processor_key = processor_key
        self.placeholders_key = placeholders_key
        self.question_key = question_key
        self.device = device
        self.inputs_key = inputs_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        from framework.ops.vlm_utils import build_vlm_messages, prepare_vision_inputs
        
        processor = item.get(self.processor_key)
        if processor is None:
            item["_skip"] = True
            item["_error"] = "no processor"
            return item
        
        placeholders = item.get(self.placeholders_key, [])
        question = item.get(self.question_key, "")
        
        messages = build_vlm_messages(placeholders, question)
        result = prepare_vision_inputs(processor, messages, self.device)
        
        if "error" in result:
            item["_skip"] = True
            item["_error"] = result["error"]
            return item
        
        item[self.inputs_key] = result["inputs"]
        item["raw_text_prompt"] = result["raw_text_prompt"]
        
        return item


@register_module("VLMGenerate")
class VLMGenerateModule(BaseModule):
    """
    Generates text using VLM model.
    
    Why Module:
    - Requires model state from upstream
    - Stateful operation (uses GPU)
    """
    
    def __init__(
        self,
        model_key: str = "model",
        processor_key: str = "processor",
        inputs_key: str = "inputs",
        max_new_tokens: int = 128,
        output_key: str = "output_text",
        **kwargs: Any,
    ):
        self.model_key = model_key
        self.processor_key = processor_key
        self.inputs_key = inputs_key
        self.max_new_tokens = max_new_tokens
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item
        
        model = item.get(self.model_key)
        processor = item.get(self.processor_key)
        inputs = item.get(self.inputs_key)
        
        if model is None or processor is None or inputs is None:
            item["_skip"] = True
            item["_error"] = "model/processor/inputs missing"
            return item
        
        try:
            import torch
            
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            
            try:
                in_ids_batch = inputs.input_ids
                generated_trimmed = [
                    out_ids[len(in_ids):] 
                    for in_ids, out_ids in zip(in_ids_batch, generated_ids)
                ]
            except Exception:
                generated_trimmed = list(generated_ids)
            
            output_texts = processor.batch_decode(
                generated_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )
            
            item[self.output_key] = output_texts[0] if output_texts else ""
            
        except Exception as e:
            item["_skip"] = True
            item["_error"] = str(e)
        
        return item


@register_module("SaveCaptionResult")
class SaveCaptionResultModule(BaseModule):
    """
    Saves caption result to JSONL file.
    
    Why Module:
    - Needs output_path configuration
    - Part of Pipeline chain
    """
    
    def __init__(
        self,
        output_path: str,
        task_type: str = "subject_driven",
        **kwargs: Any,
    ):
        self.output_path = output_path
        self.task_type = task_type

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item
        
        from framework.ops.vlm_utils import format_caption_record
        from framework.ops.io_utils import append_jsonl
        
        input_images = item.get("input_images_list", [])
        output_image = item.get("orig_img_path")
        caption_text = item.get("output_text", "")
        
        record = format_caption_record(
            input_images, output_image, caption_text, self.task_type
        )
        
        append_jsonl(self.output_path, record)
        item["saved_record"] = record
        
        return item
