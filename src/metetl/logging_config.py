"""
Модуль logging_config.py.

Настраивает логирование событий приложения в консоль и файл.

Автор: Балагур Дмитрий
"""

import logging
import os
from contextlib import contextmanager
from collections.abc import Iterator
from logging.handlers import QueueHandler, QueueListener
from multiprocessing import get_context
from typing import Any


def setup_logging() -> None:
    """
    Настраивает логирование приложения.

    В файл записываются подробные сообщения уровня DEBUG.
    В консоль выводятся сообщения уровня INFO и выше.
    """
    os.makedirs("logs", exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    file_handler = logging.FileHandler(
        "logs/app.log",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    file_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(filename)s:%(lineno)d | %(message)s",
    )

    console_formatter = logging.Formatter(
        "%(levelname)s | %(message)s",
    )

    file_handler.setFormatter(file_formatter)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

def setup_worker_logging(queue: Any) -> None:
    """Направляет сообщения рабочего процесса в общую очередь логов."""
    logger = logging.getLogger()
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(QueueHandler(queue))


@contextmanager
def worker_log_queue() -> Iterator[Any]:
    """Создаёт очередь и обработчик логов рабочих процессов.

    Yields:
        Очередь для передачи сообщений в основной процесс.
    """
    logger = logging.getLogger()
    queue = get_context("spawn").Queue()
    listener = QueueListener(queue, *logger.handlers, respect_handler_level=True)
    listener.start()
    try:
        yield queue
    finally:
        listener.stop()
        queue.close()
        queue.join_thread()
