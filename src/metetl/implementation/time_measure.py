"""
Модуль time_measure.py.

Содержит декоратор для измерения времени выполнения функций и методов.
"""

from collections.abc import Callable
import functools
import time
import logging
from typing import ParamSpec, TypeVar

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def timer(func: Callable[P, R]) -> Callable[P, R]:
    """
    Декоратор, замеряющий и записывающий в лог время выполнения функции.

    Args:
        func (Callable[P, R]): Декорируемая функция или метод.

    Returns:
        Callable[P, R]: Обёрнутая функция с подсчётом времени выполнения.
    """
    @functools.wraps(func)
    def wrapper_timer(*args: P.args, **kwargs: P.kwargs) -> R:
        start_time = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            run_time = time.perf_counter() - start_time
            logger.debug("Finished %r in %.4f secs", func.__name__, run_time)

    return wrapper_timer
