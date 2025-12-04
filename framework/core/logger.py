import loguru
import os, sys

class Logger:
    def __init__(self, name: str, level: str = "INFO", log_dir: str = "__logs__", max_bytes: int = 10 * 1024 * 1024):
        self.logger = loguru.logger
        self.logger.remove()  # Remove default logger

        os.makedirs(log_dir, exist_ok=True)
        formatter = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"

        # 控制台输出
        self.logger.add(sys.stdout, level=level, format=formatter)
        # 文件输出
        self.logger.add(os.path.join(log_dir, f"{name}.log"), level=level, format=formatter, rotation=max_bytes, encoding="utf-8")

    def set_level(self, level: str):
        pass

    def debug(self, message: str, *args, **kwargs):
        self.logger.opt(depth=1).debug(message, *args, **kwargs)

    def info(self, message: str, *args, **kwargs):
        self.logger.opt(depth=1).info(message, *args, **kwargs)

    def warning(self, message: str, *args, **kwargs):
        self.logger.opt(depth=1).warning(message, *args, **kwargs)

    def error(self, message: str, *args, **kwargs):
        self.logger.opt(depth=1).error(message, *args, **kwargs)

    def critical(self, message: str, *args, **kwargs):
        self.logger.opt(depth=1).critical(message, *args, **kwargs)

logger = Logger(name="shanhai_framework")