"""
lab4_starter.py.

Лабораторная работа №4 по курсу "Технологии программирования на Python".

Асинхронное скачивание и сохранение изображений,
параллельная обработка изображений с помощью свёртки.

Автор: Балагур Дмитрий
"""

import argparse
import asyncio
import os
import time

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import aiofiles
import aiohttp
import imageio.v3 as iio
import numpy as np

from implementation.artwork_image_processor import ArtworkImageProcessor
from implementation.custom_image_processing import CustomImageProcessing


async def download_image(
    session: aiohttp.ClientSession,
    image_url: str,
    index: int,
) -> bytes:
    """
    Асинхронно скачивает изображение по заданному URL.

    Args:
        session (aiohttp.ClientSession): HTTP-сессия.
        image_url (str): Ссылка на изображение.
        index (int): Порядковый номер изображения.

    Returns:
        bytes: Скачанное изображение в виде последовательности байтов.
    """
    print(f"Downloading image {index} started")

    async with session.get(image_url) as response:
        response.raise_for_status()
        image_data = await response.read()

    print(f"Downloading image {index} finished")

    return image_data


def process_image(
    image_data: bytes,
    index: int,
) -> tuple[bytes, bytes]:
    """
    Выполняет свёртку изображения с заданной маской.

    Args:
        image_data (bytes): Скачанное изображение.
        index (int): Порядковый номер изображения.

    Returns:
        tuple[bytes, bytes]: Исходное и обработанное изображения
            в формате PNG.
    """
    print(
        f"Convolution for image {index} started "
        f"(PID {os.getpid()})",
        flush=True,
    )

    image = iio.imread(image_data)

    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]

    processor = CustomImageProcessing()

    gray = processor._rgb_to_grayscale(image)

    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ], dtype=np.float32)

    result = processor._convolution(
        gray.astype(np.float32),
        kernel,
    )

    result = np.clip(
        np.rint(result),
        0,
        255,
    ).astype(np.uint8)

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

    print(
        f"Convolution for image {index} finished "
        f"(PID {os.getpid()})",
        flush=True,
    )

    return original_bytes, processed_bytes


async def save_image(
    image_data: bytes,
    filepath: str,
) -> None:
    """
    Асинхронно сохраняет изображение на диск.

    Args:
        image_data (bytes): Данные изображения.
        filepath (str): Путь для сохранения изображения.
    """
    print(f"Saving {filepath} started")

    async with aiofiles.open(filepath, "wb") as file:
        await file.write(image_data)

    print(f"Saving {filepath} finished")


async def handle_image(
    session: aiohttp.ClientSession,
    executor: ProcessPoolExecutor | None,
    index: int,
    item: dict[str, Any],
    output_dir: str,
) -> bool:
    """
    Управляет скачиванием, обработкой и сохранением изображения.

    Args:
        session (aiohttp.ClientSession): HTTP-сессия.
        executor (ProcessPoolExecutor | None): Пул процессов.
        index (int): Порядковый номер изображения.
        item (dict[str, Any]): Метаданные картины.
        output_dir (str): Директория для сохранения результатов.

    Returns:
        bool: Признак успешной обработки изображения.
    """
    object_id = item.get("objectID", 0)

    image_url = (
        item.get("primaryImageSmall")
        or item.get("primaryImage")
    )

    if not image_url:
        print(f"Не найдена ссылка на изображение {index}")
        return False

    try:
        image_data = await download_image(
            session,
            image_url,
            index,
        )

        if executor is not None:
            loop = asyncio.get_running_loop()

            original, processed = await loop.run_in_executor(
                executor,
                process_image,
                image_data,
                index,
            )
        else:
            original, processed = process_image(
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

        if executor is not None:
            await asyncio.gather(
                save_image(original, original_path),
                save_image(processed, processed_path),
            )
        else:
            await save_image(original, original_path)
            await save_image(processed, processed_path)

        return True

    except Exception as err:
        print(f"Ошибка обработки изображения {index}: {err}")
        return False


async def run_parallel(
    tasks: list[tuple[int, dict[str, Any]]],
    workers: int,
) -> int:
    """
    Выполняет асинхронную загрузку и параллельную обработку изображений.

    Args:
        tasks (list): Список пронумерованных метаданных картин.
        workers (int): Максимальное количество рабочих процессов.

    Returns:
        int: Количество успешно обработанных изображений.
    """
    output_dir = "lab4_results"
    os.makedirs(output_dir, exist_ok=True)

    timeout = aiohttp.ClientTimeout(total=60)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        with ProcessPoolExecutor(max_workers=workers) as executor:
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


async def run_sequential(
    tasks: list[tuple[int, dict[str, Any]]],
) -> int:
    """
    Выполняет последовательную загрузку и обработку изображений.

    Args:
        tasks (list): Список пронумерованных метаданных картин.

    Returns:
        int: Количество успешно обработанных изображений.
    """
    output_dir = "lab4_sequential_results"
    os.makedirs(output_dir, exist_ok=True)

    timeout = aiohttp.ClientTimeout(total=60)
    completed = 0

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for index, item in tasks:
            success = await handle_image(
                session,
                None,
                index,
                item,
                output_dir,
            )

            completed += int(success)

    return completed


def main() -> None:
    """
    Запускает последовательную и параллельную обработку изображений.

    Выполняет замер времени и вычисляет коэффициент ускорения.
    """
    parser = argparse.ArgumentParser(
        description="Лабораторная работа №4",
    )

    parser.add_argument(
        "--num",
        type=int,
        default=None,
        help="Количество изображений для скачивания",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Количество рабочих процессов",
    )

    args = parser.parse_args()

    if args.num is None:
        try:
            args.num = int(input("Введите количество изображений: "))
        except ValueError:
            parser.error("Необходимо ввести целое число.")

    if args.num <= 0 or args.workers <= 0:
        parser.error("Количество изображений и процессов должно быть больше 0.")

    start_total = time.perf_counter()

    processor = ArtworkImageProcessor()

    api_data = processor.get_artwork_images_json(args.num)

    if not api_data:
        print("Не удалось получить метаданные изображений.")
        return

    tasks = list(enumerate(api_data, start=1))

    print(f"Получено метаданных: {len(tasks)}")

    print("\nПоследовательная обработка")

    start_time = time.perf_counter()

    sequential_count = asyncio.run(
        run_sequential(tasks),
    )

    sequential_time = time.perf_counter() - start_time

    print("\nАсинхронная и параллельная обработка")

    start_time = time.perf_counter()

    parallel_count = asyncio.run(
        run_parallel(tasks, args.workers),
    )

    parallel_time = time.perf_counter() - start_time

    print("\nРезультаты выполнения:")

    print(f"Количество изображений: {len(tasks)}")
    print(f"Количество процессов: {args.workers}")

    print(f"Последовательно обработано: {sequential_count}")
    print(f"Параллельно обработано: {parallel_count}")

    print(f"Последовательное время: {sequential_time:.4f} сек.")
    print(f"Параллельное время: {parallel_time:.4f} сек.")

    if sequential_count == parallel_count == len(tasks):
        if parallel_time > 0:
            speedup = sequential_time / parallel_time
            print(f"Ускорение: {speedup:.4f}")
    else:
        print("Ускорение не рассчитано: обработаны не все изображения.")

    total_time = time.perf_counter() - start_total

    print(f"Общее время работы программы: {total_time:.4f} сек.")


if __name__ == "__main__":
    main()