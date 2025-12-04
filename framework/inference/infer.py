from abc import ABC
import os, sys

from framework import logger
from framework import InferenceType, ModelType, DataType, DataFormat
from framework.utils.model_utils import get_model_type, get_infer_type_by_model_type

inference_map_ = {
    InferenceType.INFERENCE_TYPE_ONNXRUNTIME: "framework.inference.onnxruntime.onnxruntime.ONNXRuntimeInference",
    InferenceType.INFERENCE_TYPE_TENSORRT: "framework.inference.tensorrt.tensorrt.TensorRTInference",
    InferenceType.INFERENCE_TYPE_OPENVINO: "framework.inference.openvino.openvino.OpenVINOInference",
}

class TensorInfo:
    def __init__(self, name: str, shape: list, dtype: DataType, data_format: DataFormat, device: str = "CPU"):
        self.name = name
        self.shape = shape
        self.dtype = dtype
        self.data_format = data_format
        self.device = device

class BaseInference(ABC):
    def __init__(self, 
                 model_path: str,
                 device = "CPU", 
                 min_shape: dict = None, 
                 max_shape: dict = None, 
                 opt_shape: dict = None):
        self.model_path = model_path
        self.device = device

        self.input_tensor_info = []
        self.output_tensor_info = []
        
    def forward(self, inputs: dict) -> dict:
        raise NotImplementedError("Subclasses must implement this method")
    
    def __call__(self, inputs: dict) -> dict:
        return self.forward(inputs)
    
    def reshape(self, new_shape: dict):
        raise NotImplementedError("Subclasses must implement this method")
    
    def get_inputs_info(self) -> list:
        return self.input_tensor_info
    
    def get_outputs_info(self) -> list:
        return self.output_tensor_info
    
    def is_dynamic_shape(self) -> bool:
        if len(self.input_tensor_info) == 0:
            logger.error("Input tensor info is empty.")
            raise ValueError("Input tensor info is empty.")

        for tensor_info in self.input_tensor_info:
            if -1 in tensor_info.shape:
                return True
        return False


class Infer:
    def __init__(self, 
                 model_path: str,
                 inference_type: InferenceType = InferenceType.INFERENCE_TYPE_DEFAULT,
                 device = "CPU",
                 min_shape: dict = None, 
                 max_shape: dict = None, 
                 opt_shape: dict = None):
        if os.path.exists(model_path) is False:
            logger.error(f"Model path does not exist: {model_path}")
            raise FileNotFoundError(f"Model path does not exist: {model_path}")
        self.model_path = model_path

        # 校验模型类型和推理类型
        self.model_type = get_model_type(model_path)
        if self.model_type == ModelType.MODEL_TYPE_NONE:
            logger.error(f"Unsupported model format for model path: {model_path}")
            raise ValueError("Unsupported model format")
        self.inference_type = inference_type if inference_type != InferenceType.INFERENCE_TYPE_DEFAULT else get_infer_type_by_model_type(self.model_type)

        self.device = device

        def register_inference(InferenceType):
            if InferenceType not in inference_map_:
                logger.error(f"Inference type {InferenceType} is not supported.")
                raise ValueError(f"Inference type {InferenceType} is not supported.")
            module_path, class_name = inference_map_[InferenceType].rsplit('.', 1)

            try:
                module = __import__(module_path, fromlist=[class_name])
                inference_class = getattr(module, class_name)
            except (ImportError, AttributeError) as e:
                logger.error(f"Failed to import {class_name} from {module_path}: {e}")
                raise ImportError(f"Failed to import {class_name} from {module_path}: {e}")
            return inference_class
        
        infer_cls = register_inference(self.inference_type)
        self.inference = infer_cls(model_path, self.device, min_shape = min_shape, max_shape = max_shape, opt_shape = opt_shape)

    def forward(self, inputs: dict) -> dict:
        return self.inference.forward(inputs)
    
    def __call__(self, inputs: dict) -> dict:
        return self.forward(inputs)
    
    def reshape(self, new_shape: dict):
        return self.inference.reshape(new_shape)
    
    def get_inputs_info(self) -> list:
        return self.inference.get_inputs_info()
    
    def get_outputs_info(self) -> list:
        return self.inference.get_outputs_info()

if __name__ == "__main__":
    inference = Infer("1.onnx")
    logger.info("BaseInference instance created.")