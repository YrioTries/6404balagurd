"""
Модуль cli.py.

Реализует консольный интерфейс приложения metetl.

Поддерживаемые команды:
- prepare: подготовка метаданных изображений;
- process: скачивание и обработка изображений;
- analyze: анализ данных из CSV-файла.

"""

import argparse
import logging

from metetl.analysis import analyze
from metetl.logging_config import setup_logging
from metetl.images import prepare, process


logger = logging.getLogger(__name__)


def main() -> None:
    """
    Обрабатывает аргументы командной строки
    и запускает соответствующую команду приложения.
    """
    setup_logging()

    parser = argparse.ArgumentParser(
        prog="metetl",
        description="Обработка коллекции Metropolitan Museum of Art.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Подготовка метаданных изображений.",
    )

    prepare_parser.add_argument(
        "--csv",
        default="MetObjects.csv",
        help="Путь к CSV-файлу.",
    )

    prepare_parser.add_argument(
        "--output",
        default="data/to_download.json",
        help="Путь для сохранения метаданных.",
    )

    prepare_parser.add_argument(
        "--num",
        type=int,
        default=5,
        help="Количество изображений.",
    )

    process_parser = subparsers.add_parser(
        "process",
        help="Скачивание и обработка изображений.",
    )

    process_parser.add_argument(
        "--input",
        default="data/to_download.json",
        help="Путь к JSON-файлу с метаданными.",
    )

    process_parser.add_argument(
        "--output",
        default="images",
        help="Директория для сохранения изображений.",
    )

    process_parser.add_argument(
        "--num",
        type=int,
        required=True,
        help="Количество изображений для обработки.",
    )

    process_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Количество рабочих процессов.",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Анализ данных из CSV-файла.",
    )

    analyze_parser.add_argument(
        "--csv",
        default="MetObjects.csv",
        help="Путь к CSV-файлу.",
    )

    analyze_parser.add_argument(
        "--output-dir",
        default="data/plots",
        help="Директория для сохранения графиков.",
    )

    analyze_parser.add_argument(
        "--chunk_size",
        type=int,
        default=25_000,
        help="Размер чанка при чтении CSV.",
    )

    analyze_parser.add_argument(
        "--window",
        type=int,
        default=50,
        help="Окно скользящего среднего.",
    )

    args = parser.parse_args()

    logger.info("Начало работы приложения.")
    logger.debug("Аргументы командной строки: %s", args)

    try:
        if args.command == "prepare":
            prepare(
                csv_path=args.csv,
                output_path=args.output,
                num=args.num,
            )

        elif args.command == "process":
            process(
                input_path=args.input,
                output_dir=args.output,
                num=args.num,
                workers=args.workers,
            )

        elif args.command == "analyze":
            analyze(
                csv_path=args.csv,
                output_dir=args.output_dir,
                chunk_size=args.chunk_size,
                window=args.window,
            )

    except Exception:
        logger.exception("Ошибка выполнения программы.")
        raise SystemExit(1)

    logger.info("Работа приложения завершена.")