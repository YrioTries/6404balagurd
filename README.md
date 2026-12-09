# metetl — Балагур Дмитрий, группа 6404

Лабораторная работа №5. Скачивание, параллельная обработка изображений и потоковый анализ коллекции Metropolitan Museum of Art.

## Установка из исходников

```powershell
python -m pip install -e .
```

## Использование

Поместите MetObjects.csv в корень проекта или укажите его путь параметром `--csv`.

```powershell
metetl --help
metetl prepare --csv MetObjects.csv --output data/to_download.json --num 6
metetl process --input data/to_download.json --output images --num 6 --workers 4
metetl analyze --csv MetObjects.csv --output-dir data/plots
```

Подробные логи: `logs/app.log`. Консоль: INFO и выше.
Альтернативный запуск: `python -m metetl --help`.

## Сборка

```powershell
python -m pip install build twine
python -m build
python -m twine check dist/*
python -m twine upload --repository testpypi dist/*
```

Для публикации требуется учётная запись TestPyPI и API-токен.
