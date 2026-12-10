"""
Лабораторная работа №1.

Скачивание и обработка изображений из коллекции
Metropolitan Museum of Art.

Автор: Балагур Дмитрий
"""

import csv
import json
import os
import random
import time

import requests
import numpy as np
import imageio.v3 as iio

from implementation.custom_image_processing import CustomImageProcessing
from implementation.image_processing import ImageProcessing

def get_painting_ids(csv_path: str) -> list[int]:
    """
    Получает идентификаторы картин из CSV-файла.

    Args:
        csv_path (str): Путь к CSV-файлу.

    Returns:
        list[int]: Список идентификаторов картин.
    """
    painting_ids = []

    with open(csv_path, encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["Classification"] == "Paintings":
                painting_ids.append(int(row["Object ID"]))

    return painting_ids

def download_painting(
        csv_path: str,
        output_dir: str,
) -> tuple[np.ndarray, int]:
    """
    Скачивает случайную картину и её метаданные.

    Args:
        csv_path (str): Путь к CSV-файлу.
        output_dir (str): Директория сохранения.

    Returns:
        tuple[np.ndarray, int]: Изображение и его идентификатор.
    """
    painting_ids = get_painting_ids(csv_path)

    random.shuffle(painting_ids)

    os.makedirs(output_dir, exist_ok=True)

    for object_id in painting_ids:
        url = (
            "https://collectionapi.metmuseum.org/"
            f"public/collection/v1/objects/{object_id}"
        )

        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()

            metadata = response.json()

            image_url = metadata.get("primaryImage")

            if not image_url:
                continue

            print(f"Скачивание картины ID={object_id}")

            start = time.perf_counter()

            response = requests.get(image_url, timeout=30)
            response.raise_for_status()

            image = iio.imread(response.content)

            if image.ndim == 3:
                image = image[:, :, :3]

            elapsed = time.perf_counter() - start

            image_path = os.path.join(
                output_dir,
                f"{object_id}_original.jpg",
            )

            json_path = os.path.join(
                output_dir,
                f"{object_id}.json",
            )

            iio.imwrite(image_path, image)

            with open(json_path, "w", encoding="utf-8") as file:
                json.dump(
                    metadata,
                    file,
                    ensure_ascii=False,
                    indent=4,
                )

            print(f"Название: {metadata.get('title')}")
            print(f"Автор: {metadata.get('artistDisplayName')}")
            print(f"Время скачивания: {elapsed:.4f} сек.")
            print(f"Изображение сохранено: {image_path}")
            print(f"Метаданные сохранены: {json_path}")

            return image, object_id

        except requests.RequestException as error:
            print(f"Ошибка скачивания: {error}")

    raise RuntimeError("Не удалось скачать изображение.")

def process_image(
        image: np.ndarray,
        object_id: int,
        output_dir: str,
) -> None:
    """
    Обрабатывает изображение собственными и библиотечными методами.

    Args:
        image (np.ndarray): Исходное изображение.
        object_id (int): Идентификатор картины.
        output_dir (str): Директория сохранения результатов.
    """
    os.makedirs(output_dir, exist_ok=True)

    processors = {
        "custom": CustomImageProcessing(),
        "lib": ImageProcessing(),
    }

    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ], dtype=np.float32)

    methods = [
        "gray",
        "mask",
        "gauss",
        "edges",
        "corners",
    ]

    for method in methods:
        results = []

        for impl_name, processor in processors.items():
            start = time.perf_counter()

            if method == "gray":
                result = processor._rgb_to_grayscale(image)

            elif method == "mask":
                gray = processor._rgb_to_grayscale(image)

                result = processor._convolution(
                    gray.astype(np.float32),
                    kernel,
                )

            elif method == "gauss":
                result = processor.gaussian_smoothing(image)

            elif method == "edges":
                result = processor.edge_detection(image)

            elif method == "corners":
                result = processor.corner_detection(image)

            elapsed = time.perf_counter() - start

            result = np.clip(
                np.rint(result),
                0,
                255,
            ).astype(np.uint8)

            output_path = os.path.join(
                output_dir,
                f"{object_id}_{method}_{impl_name}.png",
            )

            iio.imwrite(output_path, result)

            results.append(result)

            print(
                f"[{impl_name}] {method}: "
                f"{elapsed:.4f} сек."
            )

            print(f"Сохранено: {output_path}")

        if len(results) == 2:
            if results[0].shape == results[1].shape:
                difference = np.abs(
                    results[0].astype(np.float32)
                    - results[1].astype(np.float32)
                )

                print(
                    "Средняя абсолютная разница: "
                    f"{difference.mean():.4f}"
                )

def main() -> None:
    """
    Запускает скачивание и обработку случайной картины.
    """
    csv_path = "MetObjects.csv"
    output_dir = "paintings"

    print("Начало работы программы.")

    start = time.perf_counter()

    image, object_id = download_painting(
        csv_path,
        output_dir,
    )

    process_image(
        image,
        object_id,
        output_dir,
    )

    elapsed = time.perf_counter() - start

    print(f"Общее время работы: {elapsed:.4f} сек.")
    print("Работа программы завершена.")

if __name__ == "__main__":
    main()