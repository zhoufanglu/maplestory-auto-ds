"""
Custom logger for the MapleStory auto-detection system.
Creates timestamped log files and outputs to console.
"""
import logging
import os
import datetime

# 启用 Windows 控制台的 ANSI 颜色支持（Win10+）
if os.name == 'nt':
    try:
        import ctypes
        _kernel = ctypes.windll.kernel32
        _handle = _kernel.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        _mode = ctypes.c_uint32()
        if _kernel.GetConsoleMode(_handle, ctypes.byref(_mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            _kernel.SetConsoleMode(_handle, _mode.value | 0x0004)
    except Exception:
        pass


class _ConsoleFormatter(logging.Formatter):
    """控制台格式化：支持按 record.color 着色（文件日志不受影响）。"""
    COLORS = {
        'blue': '\x1b[34m',
        'cyan': '\x1b[36m',
        'yellow': '\x1b[33m',
        'red': '\x1b[31m',
    }
    RESET = '\x1b[0m'

    def format(self, record):
        text = super().format(record)
        color = getattr(record, 'color', None)
        code = self.COLORS.get(color)
        if code:
            return f'{code}{text}{self.RESET}'
        return text


class MSLogger:
    """Custom logger wrapping Python's logging module."""

    def __init__(self, name: str = "MSBot"):
        self.logger = logging.Logger(name)
        self.logger.setLevel(logging.INFO)

        # File handler: log/<name>_<timestamp>.log
        os.makedirs("log", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_path = os.path.join("log", f"{name}_{timestamp}.log")
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.DEBUG)

        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        fh.setFormatter(formatter)
        ch.setFormatter(_ConsoleFormatter(
            "[%(asctime)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))

        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

    def info(self, msg: str):
        self.logger.info(msg)

    def info_blue(self, msg: str):
        """控制台输出蓝色（文件日志保持普通格式）。"""
        self.logger.info(msg, extra={'color': 'blue'})

    def warning(self, msg: str):
        self.logger.warning(msg)

    def error(self, msg: str):
        self.logger.error(msg)

    def debug(self, msg: str):
        self.logger.debug(msg)

    def set_level(self, level: int):
        self.logger.setLevel(level)

    def add_handler(self, handler: logging.Handler):
        self.logger.addHandler(handler)


# Module-level singleton for global use
logger = MSLogger()
