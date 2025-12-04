import os, sys

from framework import logger
from framework import InferenceType, ModelType

def get_model_type(model_path: str) -> ModelType:
    if model_path.endswith(".onnx"):
        return ModelType.MODEL_TYPE_ONNX
    elif model_path.endswith(".engine") or model_path.endswith(".trt"):
        return ModelType.MODEL_TYPE_TENSORRT
    elif model_path.endswith(".xml"):
        return ModelType.MODEL_TYPE_OPENVINO
    else:
        return ModelType.MODEL_TYPE_NONE    
        

def get_infer_type_by_model_type(model_type: ModelType) -> InferenceType:
    if model_type == ModelType.MODEL_TYPE_ONNX:
        return InferenceType.INFERENCE_TYPE_ONNXRUNTIME
    elif model_type == ModelType.MODEL_TYPE_TENSORRT:
        return InferenceType.INFERENCE_TYPE_TENSORRT
    elif model_type == ModelType.MODEL_TYPE_OPENVINO:
        return InferenceType.INFERENCE_TYPE_OPENVINO
    else:
        return InferenceType.INFERENCE_TYPE_NOT_SUPPORTED
    
def print_tensor_info(tensor_info):
    from framework import TensorInfo
    assert isinstance(tensor_info, TensorInfo), "Input must be an instance of TensorInfo"
    logger.info(f"\nTensor Name: {tensor_info.name} \n"
                f"\tShape: {tensor_info.shape} \n"
                f"\tDType: {tensor_info.dtype} \n"
                f"\tDataFormat: {tensor_info.data_format} \n"
                f"\tDevice: {tensor_info.device}")