from enum import Enum
from typing import Any

class DataType(Enum):
    DATA_TYPE_NONE = 0
    DATA_TYPE_UINT8 = 1
    DATA_TYPE_INT8 = 2
    DATA_TYPE_UINT16 = 3
    DATA_TYPE_INT16 = 4
    DATA_TYPE_UINT32 = 5
    DATA_TYPE_INT32 = 6
    DATA_TYPE_UINT64 = 7
    DATA_TYPE_INT64 = 8
    DATA_TYPE_FLOAT16 = 9
    DATA_TYPE_FLOAT32 = 10
    DATA_TYPE_FLOAT64 = 11
    DATA_TYPE_NOT_SUPPORTED = 100

class DataFormat(Enum):
    DATA_FORMAT_NONE = 0
    # 1D
    DATA_FORMAT_N = 1

    # 2D
    DATA_FORMAT_NC = 2

    # 3D
    DATA_FORMAT_NCL = 3
    DATA_FORMAT_HWC = 4
    DATA_FORMAT_CHW = 5

    # 4D
    DATA_FORMAT_NCHW = 6
    DATA_FORMAT_NHWC = 7
    DATA_FORMAT_NC4HW = 8
    DATA_FORMAT_NC8HW = 9

    # 5D
    DATA_FORMAT_NCDHW = 10
    DATA_FORMAT_NDHWC = 11

    DATA_FORMAT_NOT_SUPPORTED = 100

class MediaType(Enum):
    MEDIA_TYPE_NONE = "none"
    MEDIA_TYPE_VIDEO = "video"
    MEDIA_TYPE_AUDIO = "audio"
    MEDIA_TYPE_IMAGE = "image"
    MEDIA_TYPE_TEXT = "text"
    MEDIA_TYPE_NOT_SUPPORTED = "not_supported"

class PixelFormat(Enum):
    PIXEL_FORMAT_NONE = "none"
    PIXEL_FORMAT_GRAY = "gray"
    PIXEL_FORMAT_RGB = "rgb"
    PIXEL_FORMAT_BGR = "bgr"
    PIXEL_FORMAT_RGBA = "rgba"
    PIXEL_FORMAT_BGRA = "bgra"
    PIXEL_FORMAT_YUV420P = "yuv420p"
    PIXEL_FORMAT_YUV422P = "yuv422p"
    PIXEL_FORMAT_YUV444P = "yuv444p"
    PIXEL_FORMAT_NV12 = "nv12"
    PIXEL_FORMAT_NV21 = "nv21"
    PIXEL_FORMAT_NOT_SUPPORTED = "not_supported"

class ModelType(Enum):
    MODEL_TYPE_NONE = "none"
    MODEL_TYPE_ONNX = "onnx"
    MODEL_TYPE_TENSORRT = "tensorrt"
    MODEL_TYPE_OPENVINO = "openvino"
    MODEL_TYPE_PYTORCH = "pytorch"
    MODEL_TYPE_NOT_SUPPORTED = "not_supported"

class InferenceType(Enum):
    INFERENCE_TYPE_DEFAULT = "default"
    INFERENCE_TYPE_ONNXRUNTIME = "onnxruntime"
    INFERENCE_TYPE_TENSORRT = "tensorrt"
    INFERENCE_TYPE_OPENVINO = "openvino"
    INFERENCE_TYPE_PYTORCH = "pytorch"
    INFERENCE_TYPE_NOT_SUPPORTED = "not_supported"