"""
Модуль artwork_image_processor.py.

Реализует класс ArtworkImageProcessor для скачивания картин через API
Metropolitan Museum of Art, их обработки и сохранения результатов.
"""

import csv
import os
import json
import random
from typing import Any

from implementation.artwork_image import Artwork
from implementation.time_measure import timer
import imageio.v3 as iio
import numpy as np
import requests


class ArtworkImageProcessor:
    """
    Класс для управления загрузкой, обработкой и сохранением картин музея.

    Работает с объектами класса Artwork, логирует этапы выполнения
    и замеряет время работы с помощью декоратора @timer.
    """

    def __init__(self, csv_path: str = "MetObjects.csv") -> None:
        """
        Инициализирует процессор изображений произведений искусства.

        Args:
            csv_path (str): Путь к файлу MetObjects.csv со списком объектов.
        """
        self._base_url = (
            "https://collectionapi."
            "metmuseum.org/public/collection/v1/objects"
        )
        self._csv_path = csv_path
        self._headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        }

    def _get_painting_ids(self) -> list[int]:
        """
        Извлекает список Object ID для картин из файла MetObjects.csv.

        Returns:
            list[int]: Список идентификаторов картин.
        """
        if not os.path.exists(self._csv_path):
            print(
                f"Файл {self._csv_path} не найден. "
                "Используется резервный список ID картин музея.",
            )
            return [436535, 437853, 459055, 436105, 438817, 436947, 435809]

        painting_ids: list[int] = []
        with open(self._csv_path, mode="r", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                if row.get("Classification") == "Paintings":
                    obj_id = row.get("Object ID")
                    if obj_id and obj_id.isdigit():
                        painting_ids.append(int(obj_id))

        return painting_ids

    @timer
    def get_artwork_images_json(self, limit: int = 1) -> list[dict[str, Any]]:
        """
        Загружает JSON-метаданные случайных картин из API музея Метрополитен.

        Args:
            limit (int): Количество картин для получения. По умолчанию 1.

        Returns:
            list[dict[str, Any]]: Список JSON-словарей с метаданными картин.
        """
        painting_ids = self._get_painting_ids()
        if not painting_ids:
            print("Не найдено ни одной записи с Classification='Paintings'.")
            return []

        json_list: list[dict[str, Any]] = []
        attempts = 0
        max_attempts = limit * 15

        while len(json_list) < limit and attempts < max_attempts:
            attempts += 1
            object_id = random.choice(painting_ids)
            url = f"{self._base_url}/{object_id}"

            try:
                response = requests.get(url, timeout=15)
                response.raise_for_status()
                data = response.json()
                image_url = data.get("primaryImageSmall") or data.get("primaryImage")
                if not image_url:
                    continue

                json_list.append(data)
                print(
                    f"Получен ответ на запрос от API для ID={object_id}, "
                    f"статус: {response.status_code}",
                )
            except requests.RequestException as err:
                print(f"Ошибка при запросе к API (ID={object_id}): {err}")

        return json_list

    @timer
    def _download_artwork_image(self, image_url: str) -> np.ndarray | None:
        """
        Скачивает изображение картины по URL и возвращает в виде массива NumPy.

        Args:
            image_url (str): Прямая ссылка на изображение.

        Returns:
            np.ndarray | None: Изображение в виде NumPy-массива или None при ошибке.
        """
        try:
            response = requests.get(
                image_url,
                headers=self._headers,
                timeout=30,
            )
            response.raise_for_status()
            artwork_image = iio.imread(response.content)
            if artwork_image.ndim == 3 and artwork_image.shape[2] == 4:
                artwork_image = artwork_image[:, :, :3]
            return artwork_image
        except Exception as err:
            print(f"Ошибка при загрузке изображения: {err}")
            return None

    @timer
    def _build_artwork(self, item: dict[str, Any]) -> Artwork | None:
        """
        Собирает экземпляр класса Artwork из словаря метаданных API.

        Args:
            item (dict[str, Any]): Словарь с данными объекта из JSON.

        Returns:
            Artwork | None: Готовый объект Artwork или None при ошибке загрузки.
        """
        try:
            image_url = item.get("primaryImageSmall") or item.get("primaryImage") or ""
            image = self._download_artwork_image(image_url)
            if image is None:
                print(f"Не удалось загрузить изображение, URL: {image_url}")
                return None

            object_id = int(item.get("objectID", 0))
            title = str(item.get("title") or "Без названия")
            artist = str(item.get("artistDisplayName") or "Неизвестный автор")

            return Artwork(
                image=image,
                object_id=object_id,
                title=title,
                artist=artist,
                url=image_url,
            )
        except (KeyError, IndexError, ValueError) as exception:
            print(f"Ошибка при обработке данных изображения: {exception}")
            return None

    @timer
    def json_to_artworks(
        self,
        json_list: list[dict[str, Any]],
    ) -> list[Artwork]:
        """
        Преобразует список JSON-ответов API в список объектов Artwork.

        Args:
            json_list (list[dict[str, Any]]): Список метаданных картин.

        Returns:
            list[Artwork]: Список созданных объектов Artwork.
        """
        artworks: list[Artwork] = []
        print(
            "Сборка объектов Artwork из JSON началась. "
            f"Всего JSON: {len(json_list)}",
        )

        for index, item in enumerate(json_list):
            artwork = self._build_artwork(item)
            if artwork is not None:
                artworks.append(artwork)
                print(f"Обработан json {index + 1}")

        print(
            "Создание объектов Artwork завершено. "
            f"Всего создано объектов: {len(artworks)}",
        )
        return artworks

    @timer
    def process_images(
        self,
        artworks: list[Artwork],
    ) -> list[dict[str, Any]]:
        """
        Выполняет обработку каждого изображения из списка объектов Artwork.

        Args:
            artworks (list[Artwork]): Список исходных картин.

        Returns:
            list[dict[str, Any]]: Список словарей с результатами обработки.
        """
        processed_images: list[dict[str, Any]] = []
        images_num = len(artworks)
        print(
            "Начинается обработка изображений. "
            f"Всего изображений: {images_num}.",
        )

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ], dtype=np.float32)

        for index, artwork in enumerate(artworks):
            processed_image: dict[str, Any] = {
                "original": artwork.image.copy(),

                "gray_custom": artwork.grayscale_custom(),
                "gray_lib": artwork.grayscale_lib(),

                "mask_custom": artwork.convolution_custom(kernel),
                "mask_lib": artwork.convolution_lib(kernel),

                "gauss_custom": artwork.gaussian_blur_custom(),
                "gauss_lib": artwork.gaussian_blur(),

                "edges_custom": artwork.detect_edges_custom(),
                "edges_lib": artwork.detect_edges_lib(),

                "corners_custom": artwork.detect_corners_custom(),
                "corners_lib": artwork.detect_corners_lib(),

                "object_id": artwork.object_id,
            }
            processed_images.append(processed_image)
            print(f"Обработано изображение {index + 1}...")

        print(
            "Завершена обработка изображений. "
            f"Всего изображений обработано: {images_num}",
        )
        return processed_images

    @staticmethod
    def _prepare_output_dir(folder_name: str = "lab2_results") -> str:
        """
        Создаёт директорию для сохранения результатов и возвращает её путь.

        Args:
            folder_name (str): Имя выходной директории.

        Returns:
            str: Полный путь к директории.
        """
        target_dir = os.path.join(os.getcwd(), folder_name)
        os.makedirs(target_dir, exist_ok=True)
        print(f"Создана директория для сохранения изображений: {target_dir}")
        return target_dir

    @staticmethod
    def _prepare_output_dir(folder_name: str = "lab2_results") -> str:
        """
        Создаёт директорию для сохранения результатов и возвращает её путь.

        Args:
            folder_name (str): Имя выходной директории.

        Returns:
            str: Полный путь к директории.
        """
        target_dir = os.path.join(os.getcwd(), folder_name)
        os.makedirs(target_dir, exist_ok=True)
        print(f"Создана директория для сохранения изображений: {target_dir}")
        return target_dir

    @timer
    def save_processed_images(
        self,
        processed_images: list[dict[str, Any]],
    ) -> None:
        """
        Сохраняет оригиналы и результаты обработки на диск.

        Args:
            processed_images (list[dict[str, Any]]): Список обработанных данных.
        """
        if not processed_images:
            print("Нет изображений для сохранения.")
            return

        target_dir = self._prepare_output_dir()
        images_num = len(processed_images)
        print(
            "Начинается сохранение изображений. "
            f"Всего изображений: {images_num}.",
        )

        for index, processed_image in enumerate(processed_images):
            file_name = f"{index + 1}_{processed_image['object_id']}"
            try:
                for method, image in processed_image.items():
                    if method == "object_id":
                        continue

                    iio.imwrite(
                        os.path.join(target_dir, f"{file_name}_{method}.jpg"),
                        image,
                    )

                print(f"Сохранено изображение {index + 1}...")

            except Exception as err:
                print(f"Ошибка при сохранении изображения {index + 1}: {err}")

        print(
            "Сохранение завершено. "
            f"Всего изображений сохранено: {images_num}. "
            f"Путь к директории: {target_dir}",
        )

    @timer
    def save_images(self, artworks: list[Artwork]) -> None:
        """
        Сохраняет список объектов Artwork на диск.

        Args:
            artworks (list[Artwork]): Список объектов Artwork для сохранения.
        """
        if not artworks:
            print("Нет изображений для сохранения.")
            return

        target_dir = self._prepare_output_dir()
        images_num = len(artworks)
        print(
            "Начинается сохранение изображений. "
            f"Всего изображений: {images_num}.",
        )

        for index, artwork in enumerate(artworks):
            file_name = f"{index + 1}_{artwork.object_id}"
            try:
                iio.imwrite(
                    os.path.join(target_dir, f"{file_name}.jpg"),
                    artwork.image,
                )
                print(f"Сохранено изображение {index + 1}...")
            except Exception as err:
                print(f"Ошибка при сохранении изображения {index + 1}: {err}")

        print(
            "Сохранение завершено. "
            f"Всего изображений сохранено: {images_num}. "
            f"Путь к директории: {target_dir}",
        )

    def save_metadata(self, json_list: list[dict[str, Any]]) -> None:
        """Сохраняет метаданные картин в JSON-файлы."""
        target_dir = self._prepare_output_dir()

        for item in json_list:
            object_id = item.get("objectID", 0)

            path = os.path.join(target_dir, f"{object_id}.json")

            with open(path, "w", encoding="utf-8") as file:
                json.dump(item, file, ensure_ascii=False, indent=4)
