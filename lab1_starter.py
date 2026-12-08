"""
lab1_starter.py.

Лабораторная работа №1 по курсу "Технологии программирования на Python".

Модуль предназначен для демонстрации работы с обработкой изображений
с помощью библиотек OpenCV и NumPy.

Автор: Балагур Дмитрий
"""

import os
import time

import imageio.v3 as iio
import numpy as np

from implementation.custom_image_processing import CustomImageProcessing
from implementation.image_processing import ImageProcessing


def main() -> None:
    """
    Запускает обработку тестовых изображений
    в библиотечной (lib) и пользовательской (custom) реализациях.
    """
    tasks = [
        ("gray", "test_image/cat.jpg"),
        ("mask", "test_image/cat.jpg"),
        ("gauss", "test_image/cat.jpg"),
        ("edges", "test_image/cat.jpg"),
        ("corners", "test_image/chess_desk.jpg"),
    ]

    processors = {
        "lib": ImageProcessing(),
        "custom": CustomImageProcessing(),
    }

    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ], dtype=np.float32)

    for method, image_path in tasks:
        if not os.path.exists(image_path):
            print(f"Файл не найден: {image_path}")
            continue

        img = iio.imread(image_path)
        base, _ = os.path.splitext(image_path)

        results = {}

        for impl_name, processor in processors.items():
            start_time = time.perf_counter()

            if method == "gray":
                result = processor._rgb_to_grayscale(img)

            elif method == "mask":
                gray = processor._rgb_to_grayscale(img)
                result = processor._convolution(
                    gray.astype(np.float32),
                    kernel,
                )

            elif method == "gauss":
                result = processor.gaussian_smoothing(img)

            elif method == "edges":
                result = processor.edge_detection(img)

            elif method == "corners":
                result = processor.corner_detection(img)

            elapsed_time = time.perf_counter() - start_time

            result = np.clip(
                np.rint(result), 0, 255,
            ).astype(np.uint8)

            output_path = f"{base}_{method}_{impl_name}.png"
            iio.imwrite(uri=output_path, image=result)

            results[impl_name] = result

            print(
                f"[{impl_name}] {image_path} ({method}) -> {output_path} "
                f"за {elapsed_time:.4f} сек.",
            )

        difference = np.mean(
            np.abs(
                results["custom"].astype(np.float32)
                - results["lib"].astype(np.float32),
            ),
        )

        print(f"Средняя абсолютная разница: {difference:.4f}\n")


if __name__ == "__main__":
    main()