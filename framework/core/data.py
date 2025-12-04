from common_type import DataType, DataFormat, MediaType, PixelFormat
from abc import ABC, abstractmethod

import torch
import numpy

class Data(ABC):
    def __init__(self, data_type: DataType, 
                 data_format: DataFormat, 
                 media_type: MediaType = MediaType.MEDIA_TYPE_NONE, 
                 pixel_format: PixelFormat = None,
                 data_handler: torch.Tensor | numpy.ndarray = None,
                 data_handler_type: str = "torch.Tensor"):
        self.data_type = data_type
        self.data_format = data_format
        self.media_type = media_type
        self.pixel_format = pixel_format


if __name__ == "__main__":
    data = Data(DataType.DATA_TYPE_FLOAT32, DataFormat.DATA_FORMAT_N)
    print("Data instance created.")