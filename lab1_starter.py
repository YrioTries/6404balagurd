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
from implementation.custom_image_processing import CustomImageProcessing
from implementation.image_processing import ImageProcessing


def main() -> None:
    """
    Запускает обработку тестовых изображений методами edges и corners
    в библиотечной (lib) и пользовательской (custom) реализациях.
    """
    tasks = [
        ("edges", "test_image/cat.jpg"),
        ("corners", "test_image/chess_desk.jpg"),
    ]
    processors = {
        "lib": ImageProcessing(),
        "custom": CustomImageProcessing(),
    }

    for method, image_path in tasks:
        if not os.path.exists(image_path):
            print(f"Файл не найден: {image_path}")
            continue

        img = iio.imread(image_path)
        base, _ = os.path.splitext(image_path)

        for impl_name, processor in processors.items():
            start_time = time.perf_counter()

            if method == "edges":
                result = processor.edge_detection(img)
            else:
                result = processor.corner_detection(img)

            elapsed_time = time.perf_counter() - start_time
            output_path = f"{base}_{method}_{impl_name}.png"
            iio.imwrite(uri=output_path, image=result)

            print(
                f"[{impl_name}] {image_path} ({method}) -> {output_path} "
                f"за {elapsed_time:.4f} сек.",
            )


if __name__ == "__main__":
    main()
