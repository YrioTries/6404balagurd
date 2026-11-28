"""
main.py.

Лабораторная работа №1 по курсу "Технологии программирования на Python".

Модуль предназначен для демонстрации работы с обработкой изображений
с помощью библиотеки NumPy.

Автор: Балагур Дмитрий
"""

import argparse
import os
import time

import imageio.v3 as iio
from implementation import CustomImageProcessing, ImageProcessing


def main() -> None:
    """
    Консольный интерфейс для применения методов обработки к изображению.

    Запуск:
        python main.py <метод> <путь_к_изображению> [-o путь] [-i custom|lib]

    Аргументы:
        метод: edges | corners | circles
        путь_к_изображению: путь к входному изображению
        -o, --output: путь для сохранения результата
        -i, --impl: выбор реализации (custom или lib)
    """
    parser = argparse.ArgumentParser(
        description="Обработка изображения с помощью методов ImageProcessing",
    )

    parser.add_argument(
        "method",
        choices=["edges", "corners", "circles"],
        help="Метод обработки: edges, corners, circles",
    )
    parser.add_argument(
        "input",
        help="Путь к входному изображению",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Путь для сохранения результата (по умолчанию: <input>_result.png)",
    )
    parser.add_argument(
        "-i",
        "--impl",
        choices=["custom", "lib"],
        default="lib",
        help="Реализация алгоритма: custom (NumPy) или lib (OpenCV)",
    )

    args = parser.parse_args()

    img = iio.imread(args.input)
    if img is None:
        print(f"Ошибка: не удалось загрузить изображение {args.input}")
        return

    if args.impl == "lib":
        processor = ImageProcessing()
    else:
        processor = CustomImageProcessing()

    start_time = time.perf_counter()

    if args.method == "edges":
        result = processor.edge_detection(img)
    elif args.method == "corners":
        result = processor.corner_detection(img)
    elif args.method == "circles":
        result = processor.circle_detection(img)
    else:
        print("Ошибка: неизвестный метод")
        return

    elapsed_time = time.perf_counter() - start_time
    print(f"Время выполнения ({args.method}, {args.impl}): {elapsed_time:.4f} сек.")

    if args.output:
        output_path = args.output
    else:
        base, _ = os.path.splitext(args.input)
        output_path = f"{base}_result.png"

    iio.imwrite(uri=output_path, image=result)
    print(f"Результат сохранен в {output_path}")


if __name__ == "__main__":
    main()
