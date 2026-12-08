"""
main.py

Лабораторная работа №1 по курсу "Технологии программирования на Python".

Модуль предназначен для демонстрации работы с обработкой изображений
с помощью библиотек NumPy и OpenCV.

Автор: Балагур Дмитрий
"""

import argparse
import os
import time

import imageio.v3 as iio
import numpy as np

from implementation import ImageProcessing
from implementation import CustomImageProcessing


def main() -> None:
    """
    Консольный интерфейс для применения методов обработки изображений.

    Методы обработки:
        gray — преобразование в оттенки серого;
        mask — свёртка изображения с двумерной маской;
        gauss — гауссовское сглаживание;
        edges — обнаружение границ;
        corners — обнаружение углов.

    Запуск:
        python main.py <метод> <путь_к_изображению>

    Аргументы:
        method: метод обработки изображения.
        input: путь к входному изображению.
        -o, --output: путь для сохранения результата.
        -i, --impl: выбор реализации (custom, lib, both).
    """
    parser = argparse.ArgumentParser(
        description="Обработка изображения",
    )

    parser.add_argument(
        "method",
        choices=["gray", "mask", "gauss", "edges", "corners"],
        help="Метод обработки изображения",
    )

    parser.add_argument(
        "input",
        help="Путь к входному изображению",
    )

    parser.add_argument(
        "-o", "--output",
        help="Путь для сохранения результата",
    )

    parser.add_argument(
        "-i", "--impl",
        choices=["custom", "lib", "both"],
        default="both",
        help="Выбор реализации алгоритма",
    )

    args = parser.parse_args()

    img = iio.imread(args.input)

    processors = {
        "custom": CustomImageProcessing(),
        "lib": ImageProcessing(),
    }

    if args.impl != "both":
        processors = {
            args.impl: processors[args.impl],
        }

    results = {}

    for impl_name, processor in processors.items():

        start_time = time.perf_counter()

        if args.method == "gray":
            result = processor._rgb_to_grayscale(img)

        elif args.method == "mask":
            gray = processor._rgb_to_grayscale(img)

            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0],
            ], dtype=np.float32)

            result = processor._convolution(
                gray.astype(np.float32),
                kernel,
            )

        elif args.method == "gauss":
            result = processor.gaussian_smoothing(img)

        elif args.method == "edges":
            result = processor.edge_detection(img)

        elif args.method == "corners":
            result = processor.corner_detection(img)

        elapsed_time = time.perf_counter() - start_time

        result = np.clip(
            np.rint(result), 0, 255,
        ).astype(np.uint8)

        if args.output:
            base, ext = os.path.splitext(args.output)
            output_path = f"{base}_{impl_name}{ext or '.png'}"
        else:
            base, _ = os.path.splitext(args.input)
            output_path = f"{base}_{args.method}_{impl_name}.png"

        iio.imwrite(uri=output_path, image=result)

        results[impl_name] = result

        print(
            f"[{impl_name}] Время выполнения: "
            f"{elapsed_time:.6f} сек.",
        )

        print(f"Результат сохранён в {output_path}")

    if args.impl == "both":
        difference = np.mean(
            np.abs(
                results["custom"].astype(np.float32)
                - results["lib"].astype(np.float32),
            ),
        )

        print(f"Средняя абсолютная разница: {difference:.4f}")


if __name__ == "__main__":
    main()