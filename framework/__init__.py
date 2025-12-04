"""
Framework package 
"""
from .core.logger import logger
from .core.common_type import *
from .inference import Infer, TensorInfo

__all__ = ['logger', 'Infer', 'TensorInfo']