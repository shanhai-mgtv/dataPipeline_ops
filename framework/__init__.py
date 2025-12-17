"""
Framework package 

Architecture:
- Infer: 统一推理接口(ONNX/TensorRT/OpenVINO)
- Module: Pipeline 节点, 通过 @register_module 注册, 支持 JSON 配置
- Pipeline: 编排 Module, 支持 list/JSON 构造
- ops: 纯工具函数
"""
from .core.logger import logger
from .core.common_type import *
from .inference import Infer, TensorInfo
from .pipeline import Pipeline
from .modules import BaseModule, register_module, create_module
from .data_loader import BaseDataLoader

__all__ = [
    'logger',
    'Infer',
    'TensorInfo',
    'Pipeline',
    'BaseModule',
    'register_module',
    'create_module',
    'BaseDataLoader',
]