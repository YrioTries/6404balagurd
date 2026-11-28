"""
Модуль time_measure.py.

Содержит декоратор для измерения времени выполнения функций и методов.
"""

from collections.abc import Callable
import functools
import time
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def timer(func: Callable[P, R]) -> Callable[P, R]:
    """
    Декоратор, замеряющий и выводящий в консоль время выполнения функции.

    Args:
        func (Callable[P, R]): Декорируемая функция или метод.

    Returns:
        Callable[P, R]: Обёрнутая функция с подсчётом времени выполнения.
    """
    @functools.wraps(func)
    def wrapper_timer(*args: P.args, **kwargs: P.kwargs) -> R:
        start_time = time.perf_counter()
        value = func(*args, **kwargs)
        end_time = time.perf_counter()
        run_time = end_time - start_time
        print(f"Finished {func.__name__!r} in {run_time:.4f} secs")
        return value

    return wrapper_timer
