"""
lab2_starter.py.

Лабораторная работа №2 по курсу "Технологии программирования на Python".

Автор: Балагур Дмитрий
"""

from implementation import Artwork, ArtworkImageProcessor


def main() -> None:
    """
    Точка входа для демонстрации объектно-ориентированной обработки картин.
    """
    try:
        limit = int(input("Введите количество изображений: "))
        if limit > 100:
            print(
                "Максимальное количество изображений за один запрос - 100. "
                "Установлено 100.",
            )
            limit = 100

        processor = ArtworkImageProcessor()
        api_data = processor.get_artwork_images_json(limit)

        if api_data:
            processor.save_metadata(api_data)

            artworks = processor.json_to_artworks(api_data)
            if not artworks:
                print("Не удалось создать ни одного объекта Artwork.")
                return

            print(f"\nИнформация о первой картине: {artworks[0]}")
            processed_data = processor.process_images(artworks)
            processor.save_processed_images(processed_data)

            edges_art = Artwork(
                image=artworks[0].detect_edges_custom(),
                object_id=artworks[0].object_id,
                title=f"{artworks[0].title}_edges",
                artist=artworks[0].artist,
                url=artworks[0].url,
            )
            blur_art = Artwork(
                image=artworks[0].gaussian_blur(),
                object_id=artworks[0].object_id,
                title=f"{artworks[0].title}_blur",
                artist=artworks[0].artist,
                url=artworks[0].url,
            )

            image_sum = artworks[0] + edges_art
            image_sub = artworks[0] - blur_art
            processor.save_images([image_sum, image_sub, blur_art])

    except ValueError as err:
        print(f"Ошибка: {err}")
    except Exception as err:
        print(f"Неожиданная ошибка: {err}")


if __name__ == "__main__":
    main()
