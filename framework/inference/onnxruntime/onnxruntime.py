from ..infer import BaseInference

from framework import logger
from framework import InferenceType, ModelType
from framework import TensorInfo, DataFormat, DataType
from framework.utils.model_utils import print_tensor_info

import onnxruntime as ort
import numpy as np
import torch

class ONNXRuntimeConverter:
    @staticmethod
    def convert_dtype_from_onnx(onnx_dtype: str) -> DataType:
        if onnx_dtype == 'tensor(float)':
            return DataType.DATA_TYPE_FLOAT32
        elif onnx_dtype == 'tensor(int32)':
            return DataType.DATA_TYPE_INT32
        elif onnx_dtype == 'tensor(int64)':
            return DataType.DATA_TYPE_INT64
        else:
            logger.warning(f"Unsupported ONNX dtype: {onnx_dtype}, defaulting to FLOAT32")
            return DataType.DATA_TYPE_NONE
        
    @staticmethod
    def convert_dformat_from_onnx(shape: list) -> DataFormat:
        if len(shape) == 4:
            return DataFormat.DATA_FORMAT_NCHW
        elif len(shape) == 3:
            return DataFormat.DATA_FORMAT_NCL
        elif len(shape) == 2:
            return DataFormat.DATA_FORMAT_NC
        elif len(shape) == 1:
            return DataFormat.DATA_FORMAT_N
        else:
            logger.warning(f"Unsupported ONNX tensor shape: {shape}, defaulting to NONE")
            return DataFormat.DATA_FORMAT_NONE

class ONNXRuntimeInference(BaseInference):
    def __init__(self, 
                 model_path: str,
                 device = "CPU",
                 min_shape: dict = None, 
                 max_shape: dict = None, 
                 opt_shape: dict = None):
        super().__init__(model_path, device)
        
        provider = 'CUDAExecutionProvider' if 'CUDA' in device and torch.cuda.is_available() else 'CPUExecutionProvider'
        self.session = ort.InferenceSession(model_path, providers=[provider])

        onnx_inputs = self.session.get_inputs()
        for input in onnx_inputs:
            tensor_info = TensorInfo(
                name=input.name,
                shape=[d if isinstance(d, int) else -1 for d in input.shape],
                dtype=ONNXRuntimeConverter.convert_dtype_from_onnx(input.type),
                data_format=ONNXRuntimeConverter.convert_dformat_from_onnx(input.shape),
                device=device
            )
            self.input_tensor_info.append(tensor_info)
            print_tensor_info(tensor_info)

        onnx_outputs = self.session.get_outputs()
        for output in onnx_outputs:
            tensor_info = TensorInfo(
                name=output.name,
                shape=[d if isinstance(d, int) else -1 for d in output.shape],
                dtype=ONNXRuntimeConverter.convert_dtype_from_onnx(output.type),
                data_format=ONNXRuntimeConverter.convert_dformat_from_onnx(output.shape),
                device=device
            )
            self.output_tensor_info.append(tensor_info)
            print_tensor_info(tensor_info)

        logger.info(f"ONNX Runtime Inference initialized with model: {model_path} on device: {device}")
        
    def forward(self, inputs: dict) -> dict:
        if not isinstance(inputs, dict):
            logger.error("Inputs must be provided as a dictionary")
            raise ValueError("Inputs must be provided as a dictionary")
        
        device = None
        is_torch = False
        
        ort_inputs = {}

        for name, data in inputs.items():
            if isinstance(data, torch.Tensor):
                device = data.device
                is_torch = True
            ort_inputs[name] = data.cpu().numpy() if isinstance(data, torch.Tensor) else data

        ort_outputs = self.session.run(None, ort_inputs)

        outputs = {}
        for output, name in zip(ort_outputs, [info.name for info in self.output_tensor_info]):
            outputs[name] = output if is_torch is False else torch.from_numpy(output).to(device)

        return outputs
    
    def __call__(self, inputs):
        return super().__call__(inputs)
    
    def reshape(self, new_shape: dict):
        assert isinstance(new_shape, dict), "new_shape must be a dictionary"
        assert len(new_shape) > 0, "new_shape dictionary is empty"

        for name, shape in new_shape.items():
            for tensor_info in self.input_tensor_info:
                if tensor_info.name == name:
                    tensor_info.shape = shape
                    break