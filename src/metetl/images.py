"""
Модуль images.py.

Подготовка метаданных, асинхронное скачивание,
параллельная обработка и сохранение изображений.

Автор: Балагур Дмитрий
"""

import asyncio
import json
import logging
import os
import time

from concurrent.futures import ProcessPoolExecutor
from typing import Any
from multiprocessing import get_context

import aiofiles
import aiohttp
import imageio.v3 as iio
import numpy as np

from metetl.logging_config import setup_worker_logging, worker_log_queue

from metetl.implementation.artwork_image_processor import (
    ArtworkImageProcessor,
)

from metetl.implementation.artwork_image import Artwork

logger = logging.getLogger(__name__)

def prepare(
    csv_path: str,
    output_path: str,
    num: int = 5,
) -> None:
    """
    Получает метаданные изображений и сохраняет их в JSON.

    Args:
        csv_path (str): Путь к CSV-файлу.
        output_path (str): Путь к выходному JSON-файлу.
        num (int): Количество изображений.
    """
    if num <= 0:
        raise ValueError("Количество изображений должно быть больше нуля.")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    logger.info("Подготовка метаданных изображений.")

    processor = ArtworkImageProcessor(csv_path=csv_path)

    api_data = processor.get_artwork_images_json(num)

    if not api_data:
        raise RuntimeError("Не удалось получить метаданные.")

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True,
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            api_data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info("Получено метаданных: %s", len(api_data))
    logger.info("Метаданные сохранены: %s", output_path)


async def download_image(
    session: aiohttp.ClientSession,
    image_url: str,
    index: int,
) -> bytes:
    """
    Асинхронно скачивает изображение.

    Args:
        session: HTTP-сессия.
        image_url (str): URL изображения.
        index (int): Порядковый номер изображения.

    Returns:
        bytes: Содержимое изображения.
    """
    logger.debug("Скачивание изображения %s начато.", index)

    async with session.get(image_url) as response:
        response.raise_for_status()
        image_data = await response.read()

    logger.debug("Скачивание изображения %s завершено.", index)

    return image_data


def process_image(
    image_data: bytes,
    index: int,
) -> tuple[bytes, bytes]:
    """
    Выполняет свёртку изображения.

    Args:
        image_data (bytes): Исходное изображение.
        index (int): Порядковый номер изображения.

    Returns:
        tuple[bytes, bytes]: Оригинал и обработанное изображение.
    """
    logger.debug(
        "Свёртка изображения %s начата. PID: %s",
        index,
        os.getpid(),
    )

    image = iio.imread(image_data)

    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]

    artwork = Artwork(image=image)

    kernel = np.array(
        [
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ],
        dtype=np.float32,
    )

    result = artwork.convolution_custom(kernel)

    original_bytes = iio.imwrite(
        "<bytes>",
        image,
        extension=".png",
    )

    processed_bytes = iio.imwrite(
        "<bytes>",
        result,
        extension=".png",
    )

    logger.debug(
        "Свёртка изображения %s завершена. PID: %s",
        index,
        os.getpid(),
    )

    return original_bytes, processed_bytes


async def save_image(
    image_data: bytes,
    filepath: str,
) -> None:
    """
    Асинхронно сохраняет изображение.

    Args:
        image_data (bytes): Содержимое изображения.
        filepath (str): Путь сохранения.
    """
    logger.debug("Сохранение файла %s начато.", filepath)

    async with aiofiles.open(filepath, "wb") as file:
        await file.write(image_data)

    logger.debug("Файл %s сохранён.", filepath)


async def handle_image(
    session: aiohttp.ClientSession,
    executor: ProcessPoolExecutor,
    index: int,
    item: dict[str, Any],
    output_dir: str,
) -> bool:
    """
    Выполняет скачивание, обработку и сохранение изображения.

    Args:
        session: HTTP-сессия.
        executor: Пул рабочих процессов.
        index (int): Порядковый номер изображения.
        item (dict): Метаданные изображения.
        output_dir (str): Директория сохранения.

    Returns:
        bool: Результат обработки.
    """
    object_id = item.get("objectID", 0)

    image_url = (
        item.get("primaryImageSmall")
        or item.get("primaryImage")
    )

    if not image_url:
        logger.error("Изображение %s не имеет URL.", index)
        return False

    try:
        image_data = await download_image(
            session,
            image_url,
            index,
        )

        loop = asyncio.get_running_loop()

        original, processed = await loop.run_in_executor(
            executor,
            process_image,
            image_data,
            index,
        )

        original_path = os.path.join(
            output_dir,
            f"{index}_{object_id}_original.png",
        )

        processed_path = os.path.join(
            output_dir,
            f"{index}_{object_id}_processed.png",
        )

        await asyncio.gather(
            save_image(original, original_path),
            save_image(processed, processed_path),
        )

        return True

    except Exception:
        logger.exception(
            "Ошибка обработки изображения %s.",
            index,
        )

        return False

async def run_parallel(
    tasks: list[tuple[int, dict[str, Any]]],
    workers: int,
    output_dir: str,
) -> int:
    """
    Запускает параллельную обработку изображений.

    Args:
        tasks (list): Список задач обработки.
        workers (int): Количество рабочих процессов.
        output_dir (str): Директория сохранения.

    Returns:
        int: Количество успешно обработанных изображений.
    """
    os.makedirs(output_dir, exist_ok=True)

    timeout = aiohttp.ClientTimeout(total=60)

    async with aiohttp.ClientSession(
        timeout=timeout,
    ) as session:

        with worker_log_queue() as queue, ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=setup_worker_logging,
            initargs=(queue,),
        ) as executor:

            results = await asyncio.gather(
                *[
                    handle_image(
                        session,
                        executor,
                        index,
                        item,
                        output_dir,
                    )
                    for index, item in tasks
                ]
            )

    return sum(results)

def process(
    input_path: str,
    output_dir: str,
    num: int,
    workers: int = 4,
) -> None:
    """
    Запускает обработку изображений из JSON-файла.

    Args:
        input_path (str): Путь к JSON-файлу.
        output_dir (str): Директория сохранения.
        num (int): Количество изображений.
        workers (int): Количество рабочих процессов.
    """
    if num <= 0 or workers <= 0:
        raise ValueError(
            "Количество изображений и процессов должно быть больше нуля.",
        )

    with open(input_path, "r", encoding="utf-8") as file:
        api_data = json.load(file)

    if not isinstance(api_data, list):
        raise ValueError("JSON должен содержать список метаданных.")

    if len(api_data) < num:
        raise ValueError(
            f"Запрошено {num} изображений, "
            f"но доступно только {len(api_data)}.",
        )

    tasks = list(
        enumerate(api_data[:num], start=1)
    )

    logger.info("Начинается обработка изображений.")

    logger.debug(
        "Количество изображений: %s, процессов: %s",
        num,
        workers,
    )

    start_time = time.perf_counter()

    completed = asyncio.run(
        run_parallel(
            tasks,
            workers,
            output_dir,
        )
    )

    elapsed = time.perf_counter() - start_time

    logger.info(
        "Обработано изображений: %s из %s",
        completed,
        len(tasks),
    )

    logger.info("Время обработки: %.4f сек.", elapsed)
    logger.info("Директория результатов: %s", output_dir)

    if completed != len(tasks):
        raise RuntimeError("Не все изображения обработаны.")