from setuptools import setup, find_packages



setup(
    name="framework",
    version="0.1.0",
    packages=find_packages(),
    install_requires = ["loguru", "torch", "torchvision", "numpy"]
)