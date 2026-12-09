"""
Модуль image_processing.py.

Реализация интерфейса IImageProcessing с использованием библиотеки OpenCV.
"""

from metetl.interfaces.i_image_processing import IImageProcessing
import numpy as np
import cv2

class ImageProcessing(IImageProcessing):
    """
    Реализация интерфейса IImageProcessing с использованием библиотеки OpenCV.

    Предоставляет методы для обработки изображений, включая свёртку, преобразование
    в оттенки серого, гамма-коррекцию, а также обнаружение границ, углов и окружностей.

    Методы:
        _convolution(image, kernel): Выполняет свёртку изображения с ядром.
        _rgb_to_grayscale(image): Преобразует RGB-изображение в оттенки серого.
        _gamma_correction(image, gamma): Применяет гамма-коррекцию.
        edge_detection(image): Обнаруживает границы (Canny).
        corner_detection(image): Обнаруживает углы (Harris).
        circle_detection(image): Обнаруживает окружности (HoughCircles).
    """

    def _convolution(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        Использует функцию cv2.filter2D для применения ядра к изображению.

        Аргументы:
            image (np.ndarray): Входное изображение (может быть цветным или чёрно-белым).
            kernel (np.ndarray): Ядро свёртки (матрица).

        Возвращает:
            np.ndarray: Изображение после применения свёртки.
        """
        return cv2.filter2D(
            image,
            -1,
            kernel,
            borderType=cv2.BORDER_CONSTANT,
        )

    def gaussian_smoothing(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет гауссовское сглаживание изображения
        с использованием библиотеки OpenCV.

        Args:
            image (np.ndarray): Входное изображение.

        Returns:
            np.ndarray: Изображение после гауссовского сглаживания.
        """
        if image.ndim == 3:
            image = self._rgb_to_grayscale(image)

        return cv2.GaussianBlur(
            image,
            (3, 3),
            sigmaX=0,
            borderType=cv2.BORDER_CONSTANT,
        )

    def _rgb_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Использует функцию cv2.cvtColor для преобразования цветного изображения
        в чёрно-белое.

        Аргументы:
            image (np.ndarray): Входное RGB-изображение.

        Возвращает:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """
        if image.ndim == 2:
            return image

        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    def _gamma_correction(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Применяет гамма-коррекцию к изображению.

        Коррекция осуществляется с помощью таблицы преобразования значений пикселей.

        Аргументы:
            image (np.ndarray): Входное изображение.
            gamma (float): Коэффициент гамма-коррекции (>0).

        Возвращает:
            np.ndarray: Изображение после гамма-коррекции.
        """
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
        return cv2.LUT(image, table)

    def edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение границ на изображении.

        Использует оператор Кэнни (cv2.Canny) для выделения границ.
        Предварительно изображение преобразуется в оттенки серого.

        Аргументы:
            image (np.ndarray): Входное изображение (RGB).

        Возвращает:
            np.ndarray: Одноканальное изображение с выделенными границами.
        """
        gray = self._rgb_to_grayscale(image)
        edges = cv2.Canny(gray, 100, 200)
        return edges

    def corner_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение углов на изображении.

        Использует алгоритм Харриса (cv2.cornerHarris) для поиска углов.
        Углы выделяются красным цветом на копии исходного изображения.

        Аргументы:
            image (np.ndarray): Входное изображение (RGB).

        Возвращает:
            np.ndarray: Изображение с выделенными углами (красные точки).
        """
        gray = self._rgb_to_grayscale(image)
        gray = np.float32(gray)
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        dst = cv2.dilate(dst, None)
        if image.ndim == 2:
            result = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            result = image.copy()
        result[dst > 0.01 * dst.max()] = [255, 0, 0]
        return result

    def circle_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение окружностей на изображении.

        Использует преобразование Хафа (cv2.HoughCircles) для поиска окружностей.
        Найденные окружности выделяются зелёным цветом, центры — красным.

        Аргументы:
            image (np.ndarray): Входное изображение (RGB).

        Возвращает:
            np.ndarray: Изображение с выделенными окружностями.
        """
        raise NotImplementedError("Метод обнаружения окружностей пока не реализован.")