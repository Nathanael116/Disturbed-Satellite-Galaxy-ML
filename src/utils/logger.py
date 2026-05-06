import logging
from logging.handlers import TimedRotatingFileHandler

from ..config import LoggerConfig

def setup_global_logger(config: LoggerConfig = LoggerConfig()) -> logging.Logger:
    logger = logging.getLogger()

    if logger.handlers:
        logger.handlers.clear()

    config.log_dir.mkdir(parents=True, exist_ok=True)

    log_file = config.log_dir / config.log_file

    logger.setLevel(config.log_level)

    formatter = logging.Formatter(config.log_format, datefmt=config.date_format)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(config.log_level)
    console_handler.setFormatter(formatter)

    file_handler = TimedRotatingFileHandler(
        log_file,
        when="midnight",
        interval=1,
        backupCount=config.backup_count,
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger