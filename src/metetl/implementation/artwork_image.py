"""
Модуль artwork_image.py.

Содержит класс Artwork и дескриптор валидации массива изображения для работы
с произведениями искусства из коллекции Metropolitan Museum of Art.
"""
import numpy as np

from metetl.implementation.custom_image_processing import CustomImageProcessing
from metetl.implementation.image_processing import ImageProcessing

class ImageDescriptor:
    """
    Дескриптор данных для проверки корректности NumPy-массива изображения.

    Гарантирует, что сохраняемое значение является непустым np.ndarray
    с размерностью 2 или 3.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        """
        Сохраняет имя внутреннего приватного атрибута.

        Args:
            owner (type): Класс-владелец дескриптора.
            name (str): Имя атрибута.
        """
        self._storage_name = f"_{name}"

    def __get__(self, instance: object | None, owner: type) -> np.ndarray:
        """
        Возвращает NumPy-массив изображения.

        Args:
            instance (object | None): Экземпляр класса.
            owner (type): Класс-владелец.

        Returns:
            np.ndarray: Массив пикселей изображения.
        """
        if instance is None:
            raise AttributeError("Доступ к атрибуту возможен только через экземпляр.")
        return getattr(instance, self._storage_name)

    def __set__(self, instance: object, value: np.ndarray) -> None:
        """
        Валидирует и сохраняет NumPy-массив изображения.

        Args:
            instance (object): Экземпляр класса.
            value (np.ndarray): Новый массив изображения.

        Raises:
            TypeError: Если передан не np.ndarray.
            ValueError: Если массив пустой или имеет неверную размерность.
        """
        if not isinstance(value, np.ndarray):
            raise TypeError("Изображение должно быть представлено как numpy.ndarray.")
        if value.size == 0 or value.ndim not in (2, 3):
            raise ValueError("Массив изображения должен быть 2D или 3D.")
        setattr(instance, self._storage_name, value)


class Artwork:
    """
    Класс для работы с изображениями произведений искусства.

    Инкапсулирует в себе изображение картины и его метаданные,
    а также методы обработки изображения (выделение контуров, углов и сглаживание).
    """

    __slots__ = (
        "_image",
        "_object_id",
        "_title",
        "_artist",
        "_url",
        "_custom_image_processor",
        "_lib_image_processor",
    )

    image = ImageDescriptor()

    def __init__(
        self,
        image: np.ndarray,
        object_id: int = 0,
        title: str = "Без названия",
        artist: str = "Неизвестный автор",
        url: str = "",
    ) -> None:
        """
        Инициализация объекта Artwork.

        Args:
            image (np.ndarray): NumPy-массив с изображением.
            object_id (int): Идентификатор объекта в коллекции музея.
            title (str): Название произведения искусства.
            artist (str): Имя художника.
            url (str): Ссылка на изображение.
        """
        self.image = image
        self._object_id = object_id
        self._title = title
        self._artist = artist
        self._url = url
        self._custom_image_processor = CustomImageProcessing()
        self._lib_image_processor = ImageProcessing()

    @property
    def object_id(self) -> int:
        """
        Возвращает идентификатор картины в API музея.

        Returns:
            int: Идентификатор объекта.
        """
        return self._object_id

    @property
    def title(self) -> str:
        """
        Возвращает название картины.

        Returns:
            str: Название произведения.
        """
        return self._title

    @property
    def artist(self) -> str:
        """
        Возвращает имя автора картины.

        Returns:
            str: Имя художника.
        """
        return self._artist

    @property
    def url(self) -> str:
        """
        Возвращает URL изображения.

        Returns:
            str: Ссылка на изображение.
        """
        return self._url

    def detect_edges_lib(self) -> np.ndarray:
        """
        Выделение границ изображения методом Кэнни (cv2.Canny).

        Returns:
            np.ndarray: Изображение с выделенными контурами.
        """
        return self._lib_image_processor.edge_detection(self.image)

    def detect_edges_custom(self) -> np.ndarray:
        """
        Выделение границ изображения методом Собеля (пользовательская реализация).

        Returns:
            np.ndarray: Изображение с выделенными контурами.
        """
        return self._custom_image_processor.edge_detection(self.image)

    def detect_corners_lib(self) -> np.ndarray:
        """
        Выделение углов библиотечным методом Харриса (cv2.cornerHarris).

        Returns:
            np.ndarray: Изображение с выделенными углами.
        """
        return self._lib_image_processor.corner_detection(self.image)

    def detect_corners_custom(self) -> np.ndarray:
        """
        Выделение углов пользовательским методом Харриса.

        Returns:
            np.ndarray: Изображение с выделенными углами.
        """
        return self._custom_image_processor.corner_detection(self.image)

    def gaussian_blur(self) -> np.ndarray:
        """
        Применяет гауссовское сглаживание к изображению.

        Returns:
            np.ndarray: Сглаженное изображение.
        """
        return self._lib_image_processor.gaussian_smoothing(self.image)

    @staticmethod
    def _to_three_channels(arr: np.ndarray) -> np.ndarray:
        """
        Приводит 2D-изображение к трёхканальному RGB-формату.

        Args:
            arr (np.ndarray): Исходный массив (2D или 3D).

        Returns:
            np.ndarray: Трёхканальный массив.
        """
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1)
        return arr

    def __str__(self) -> str:
        """
        Строковое представление объекта Artwork.

        Returns:
            str: Форматированное описание картины.
        """
        return (
            f"Artwork(id={self._object_id}, shape={self.image.shape}, "
            f"title={self._title!r}, artist={self._artist!r}, url={self._url!r})"
        )

    def __add__(self, other: object) -> "Artwork":
        """
        Перегружает оператор сложения (+) для наложения двух изображений.

        Args:
            other (object): Второй объект Artwork.

        Returns:
            Artwork: Новый объект Artwork с взвешенной суммой изображений.
        """
        if not isinstance(other, Artwork):
            return NotImplemented

        self_image = self._to_three_channels(self.image)
        other_image = self._to_three_channels(other.image)

        result_array = np.clip(
            self_image.astype(np.float32) * 0.6 + other_image.astype(np.float32) * 0.4,
            0,
            255,
        ).astype(np.uint8)

        return Artwork(
            image=result_array,
            object_id=self._object_id,
            title=f"{self._title}_add",
            artist=self._artist,
            url=self._url,
        )

    def __sub__(self, other: object) -> "Artwork":
        """
        Перегружает оператор вычитания (-) для получения разности изображений.

        Args:
            other (object): Второй объект Artwork.

        Returns:
            Artwork: Новый объект Artwork с разностью пикселей.
        """
        if not isinstance(other, Artwork):
            return NotImplemented

        self_image = self._to_three_channels(self.image)
        other_image = self._to_three_channels(other.image)

        result_array = np.clip(
            self_image.astype(np.float32) - other_image.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)

        return Artwork(
            image=result_array,
            object_id=self._object_id,
            title=f"{self._title}_sub",
            artist=self._artist,
            url=self._url,
        )

    def grayscale_custom(self) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Использует пользовательскую реализацию на основе библиотеки NumPy.

        Returns:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """
        return self._custom_image_processor._rgb_to_grayscale(self.image)

    def grayscale_lib(self) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Использует библиотечную функцию cv2.cvtColor.

        Returns:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """
        return self._lib_image_processor._rgb_to_grayscale(self.image)

    def convolution_custom(self, kernel: np.ndarray) -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        Использует пользовательскую реализацию на основе библиотеки NumPy.
        Предварительно изображение преобразуется в оттенки серого.

        Args:
            kernel (np.ndarray): Ядро свёртки (матрица).

        Returns:
            np.ndarray: Изображение после применения свёртки.
        """
        gray = self.grayscale_custom().astype(np.float32)
        result = self._custom_image_processor._convolution(gray, kernel)
        return np.clip(np.rint(result), 0, 255).astype(np.uint8)

    def convolution_lib(self, kernel: np.ndarray) -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        Использует библиотечную функцию cv2.filter2D.
        Предварительно изображение преобразуется в оттенки серого.

        Args:
            kernel (np.ndarray): Ядро свёртки (матрица).

        Returns:
            np.ndarray: Изображение после применения свёртки.
        """
        gray = self.grayscale_lib().astype(np.float32)
        result = self._lib_image_processor._convolution(gray, kernel)
        return np.clip(np.rint(result), 0, 255).astype(np.uint8)

    def gaussian_blur_custom(self) -> np.ndarray:
        """
        Применяет гауссовское сглаживание к изображению.

        Использует пользовательскую реализацию на основе библиотеки NumPy
        с применением маски Гаусса размером 3×3.

        Returns:
            np.ndarray: Изображение после гауссовского сглаживания.
        """
        return self._custom_image_processor.gaussian_smoothing(self.image)
