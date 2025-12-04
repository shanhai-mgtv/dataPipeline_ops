from framework import logger
from framework import Infer

import torch

if __name__ == "__main__":
    model_path = "models/yolox_m_8xb8-300e_humanart-fixed1.onnx"

    infer = Infer(model_path, device = "CPU")

    input_data = torch.randn(1, 3, 640, 640)
    inputs = {infer.get_inputs_info()[0].name: input_data.numpy()}
    outputs = infer(inputs)