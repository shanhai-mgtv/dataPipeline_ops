import ast
from typing import Any, Dict, List, Optional


def parse_input_images(raw_input: Any) -> List[str]:
    """
    Parse input images from various formats (string, list, etc.)
    Returns a list of image paths.
    """
    if isinstance(raw_input, str):
        try:
            parsed = ast.literal_eval(raw_input)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return [raw_input] if raw_input else []
    elif isinstance(raw_input, list):
        return raw_input
    return []


def build_placeholders(
    input_images: List[str],
    target_image: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Build placeholders list for VLM input.

    Format:
    [
        {"type": "image", "image": ref_path, "image_id": 1},
        {"type": "image", "image": ref_path, "image_id": 2},
        ...
        {"type": "image", "image": target_path}  # no image_id for target
    ]
    """
    placeholders = []
    for idx, ref_path in enumerate(input_images, start=1):
        placeholders.append({
            "type": "image",
            "image": ref_path,
            "image_id": idx
        })
    
    if target_image:
        placeholders.append({
            "type": "image",
            "image": target_image
        })
    
    return placeholders


def build_vlm_messages(
    placeholders: List[Dict[str, Any]],
    question: str,
    system_prompt: str = "You are a helpful assistant.",
) -> List[Dict[str, Any]]:
    """
    Build messages for VLM chat format.
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [*placeholders, {"type": "text", "text": question}]}
    ]


def prepare_vision_inputs(
    processor: Any,
    messages: List[Dict[str, Any]],
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Prepare vision inputs for VLM using processor.
    Returns dict with 'inputs' tensor and 'raw_text_prompt'.
    """
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        return {"error": "qwen_vl_utils not installed"}
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )
    
    try:
        inputs = inputs.to(device)
    except Exception:
        for k, v in inputs.items():
            try:
                inputs[k] = v.to(device)
            except Exception:
                pass
    
    return {
        "inputs": inputs,
        "raw_text_prompt": text,
    }


def format_caption_record(
    input_images: List[str],
    output_image: Optional[str],
    caption_text: str,
    task_type: str = "subject_driven",
) -> Dict[str, Any]:
    """
    Format caption result for saving.
    """
    return {
        "task_type": task_type,
        "instruction": caption_text,
        "input_images": input_images,
        "output_image": output_image,
    }
