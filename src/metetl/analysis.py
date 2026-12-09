"""
Модуль analysis.py.

Лабораторная работа №3 по курсу "Технологии программирования на Python".
Потоковый анализ файла MetObjects.csv в один проход с помощью генераторов
и библиотеки pandas (Вариант 1).

Автор: Балагур Дмитрий
"""

import logging
from collections.abc import Generator, Iterable
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
CURRENT_YEAR: int = 2026


def read_csv_chunk(
    filepath: str,
    chunk_size: int = 25_000,
) -> Generator[pd.DataFrame, None, None]:
    """
    Читает CSV-файл по частям с помощью pandas.read_csv(chunksize=...).

    Args:
        filepath (str): Путь к файлу MetObjects.csv.
        chunk_size (int): Количество строк в одном чанке.

    Yields:
        pd.DataFrame: Очередной фрагмент датасета.
    """
    use_cols = ["Department", "Object Begin Date"]
    for chunk in pd.read_csv(
        filepath,
        usecols=use_cols,
        chunksize=chunk_size,
        low_memory=False,
    ):
        yield chunk.dropna(subset=use_cols)


def filter_valid_dates(
    dfs: Iterable[pd.DataFrame],
    current_year: int = CURRENT_YEAR,
) -> Generator[pd.DataFrame, None, None]:
    """
    Фильтрует чанки: очищает названия отделов, отбрасывает некорректные
    и выходящие за разумные пределы даты создания объектов.

    Args:
        dfs (Iterable[pd.DataFrame]): Поток исходных чанков.
        current_year (int): Текущий год (верхняя граница дат).

    Yields:
        pd.DataFrame: Очищенный чанк с числовым столбцом begin_date.
    """
    for df in dfs:
        cleaned = df.copy()
        cleaned["Department"] = cleaned["Department"].astype(str).str.strip()
        cleaned = cleaned[cleaned["Department"] != ""]

        cleaned["begin_date"] = pd.to_numeric(
            cleaned["Object Begin Date"],
            errors="coerce",
        )
        cleaned = cleaned.dropna(subset=["begin_date"])

        valid_mask = (cleaned["begin_date"] >= -15_000) & (
            cleaned["begin_date"] <= current_year
        )
        valid_mask &= cleaned["begin_date"].mod(1).eq(0)
        cleaned = cleaned.loc[valid_mask].copy()
        cleaned["begin_date"] = cleaned["begin_date"].astype(int)
        if not cleaned.empty:
            yield cleaned[["Department", "begin_date"]]


def compute_object_age(
    dfs: Iterable[pd.DataFrame],
    current_year: int = CURRENT_YEAR,
) -> Generator[pd.DataFrame, None, None]:
    """
    Вычисляет возраст каждого объекта музея в годах.

    Args:
        dfs (Iterable[pd.DataFrame]): Поток отфильтрованных чанков.
        current_year (int): Текущий год для расчёта возраста.

    Yields:
        pd.DataFrame: Чанк с добавленным столбцом age.
    """
    for df in dfs:
        transformed = df.copy()
        transformed["age"] = current_year - transformed["begin_date"]
        yield transformed

def aggregate_department_stats(
    dfs: Iterable[pd.DataFrame],
    current_year: int = CURRENT_YEAR,
) -> Generator[tuple[pd.DataFrame, dict[str, pd.Series]], None, None]:
    """
    Агрегирует данные по отделам музея в один проход:
    находит средний возраст, 95% доверительный интервал, 95% интервал рассеяния,
    разброс дат и погодовую динамику создания объектов.

    Args:
        dfs (Iterable[pd.DataFrame]): Поток чанков со столбцами Department,
            begin_date и age.
        current_year (int): Год, использованный для расчёта возраста.

    Yields:
        tuple[pd.DataFrame, dict[str, pd.Series]]:
            Сводный DataFrame по отделам и словарь временных рядов по годам.
    """
    stats_df = pd.DataFrame(
        columns=["count", "age_sum", "age_sq_sum", "min_date", "max_date"],
    )
    yearly_counts: dict[str, dict[int, int]] = {}

    for df in dfs:
        batch_stats = df.groupby("Department").agg(
            count=("age", "count"),
            age_sum=("age", "sum"),
            age_sq_sum=("age", lambda x: float((x * x).sum())),
            min_date=("begin_date", "min"),
            max_date=("begin_date", "max"),
        )
        if stats_df.empty:
            stats_df = batch_stats
        else:
            combined = stats_df.add(batch_stats, fill_value=0)
            combined["min_date"] = np.minimum(
                stats_df["min_date"].astype(float).reindex(
                    combined.index,
                    fill_value=np.inf,
                ),
                batch_stats["min_date"].astype(float).reindex(
                    combined.index,
                    fill_value=np.inf,
                ),
            )
            combined["max_date"] = np.maximum(
                stats_df["max_date"].astype(float).reindex(
                    combined.index,
                    fill_value=-np.inf,
                ),
                batch_stats["max_date"].astype(float).reindex(
                    combined.index,
                    fill_value=-np.inf,
                ),
            )
            stats_df = combined

        for dept, group in df.groupby("Department", sort=False):
            dept_name = str(dept)
            year_vc = group["begin_date"].astype(int).value_counts()
            dept_years = yearly_counts.setdefault(dept_name, {})
            for year_val, cnt_val in year_vc.items():
                dept_years[int(year_val)] = (
                    dept_years.get(int(year_val), 0) + int(cnt_val)
                )

    if stats_df.empty:
        yield stats_df, {}
        return

    stats_df["mean_age"] = stats_df["age_sum"] / stats_df["count"]
    variance = (
        stats_df["age_sq_sum"] - (stats_df["age_sum"] ** 2) / stats_df["count"]
    ) / (stats_df["count"] - 1).replace(0, np.nan)
    stats_df["std"] = np.sqrt(np.maximum(variance, 0.0))
    # Нормальное приближение для доверительного интервала среднего.
    stats_df["ci_95"] = 1.96 * stats_df["std"] / np.sqrt(stats_df["count"])
    stats_df["date_spread"] = stats_df["max_date"] - stats_df["min_date"]

    scatter_lows: list[float] = []
    scatter_highs: list[float] = []
    for dept_name in stats_df.index:
        # Возраст восстанавливается из года создания и текущего года.
        years = yearly_counts[str(dept_name)]
        sorted_years = sorted(years, reverse=True)
        ages = current_year - np.array(sorted_years)
        counts = np.array([years[year] for year in sorted_years])
        cumulative = np.cumsum(counts)

        # Линейная интерполяция, аналогичная np.percentile.
        positions = (cumulative[-1] - 1) * np.array([0.025, 0.975])
        lower = np.floor(positions).astype(int)
        upper = np.ceil(positions).astype(int)
        low_values = ages[np.searchsorted(cumulative, lower, side="right")]
        high_values = ages[np.searchsorted(cumulative, upper, side="right")]
        q_low, q_high = low_values + (positions - lower) * (high_values - low_values)
        scatter_lows.append(float(q_low))
        scatter_highs.append(float(q_high))

    stats_df["scatter_low"] = scatter_lows
    stats_df["scatter_high"] = scatter_highs
    stats_df = stats_df.sort_values(by="mean_age", ascending=False)

    series_by_dept = {
        dept: pd.Series(years).sort_index()
        for dept, years in yearly_counts.items()
    }
    yield stats_df, series_by_dept

def plot_departments_age(
    stats_df: pd.DataFrame,
    output_dir: str,
) -> None:
    """
    Строит столбцовую диаграмму среднего возраста объектов по отделам музея
    с отображением 95% доверительного интервала и 95% интервала рассеяния.

    Args:
        stats_df (pd.DataFrame): Сводная таблица статистик по отделам.
        output_dir (str): Директория для сохранения графика.
    """
    fig, ax = plt.subplots(figsize=(13, 7))
    y_pos = np.arange(len(stats_df))
    scatter_center = (stats_df["scatter_low"] + stats_df["scatter_high"]) / 2
    scatter_half = (stats_df["scatter_high"] - stats_df["scatter_low"]) / 2

    ax.barh(
        y_pos,
        stats_df["mean_age"],
        color="#4C72B0",
        edgecolor="black",
        alpha=0.85,
        label="Средний возраст (лет)",
    )
    ax.errorbar(
        scatter_center,
        y_pos,
        xerr=scatter_half,
        fmt="none",
        ecolor="#DD8452",
        elinewidth=1.5,
        capsize=3,
        label="95% интервал рассеяния (2.5%–97.5%)",
    )
    valid_ci = stats_df["ci_95"].notna()
    ax.errorbar(
        stats_df.loc[valid_ci, "mean_age"],
        y_pos[valid_ci.to_numpy()],
        xerr=stats_df.loc[valid_ci, "ci_95"],
        fmt="o",
        color="#C44E52",
        ecolor="#C44E52",
        elinewidth=2.5,
        capsize=4,
        markersize=4,
        label="95% доверительный интервал (прибл.)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(stats_df.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Возраст объектов (лет)")
    ax.set_title(
        "Средний возраст объектов по отделам музея (95% ДИ и 95% рассеяние)",
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()

    output_path = os.path.join(output_dir, "departments_age.png")

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    logger.debug("График среднего возраста сохранён: %s", output_path)


def plot_max_spread_timeline(
    stats_df: pd.DataFrame,
    series_by_dept: dict[str, pd.Series],
    output_dir: str,
    window: int = 50,
) -> None:
    """
    Строит временной график создания объектов со скользящим средним
    для отдела музея с максимальным разбросом дат.

    Args:
        stats_df (pd.DataFrame): Сводная таблица по отделам.
        output_dir (str): Директория для сохранения графика.
        series_by_dept (dict[str, pd.Series]): Погодовая статистика по отделам.
        window (int): Ширина окна скользящего среднего в годах.
    """
    target_dept = str(stats_df["date_spread"].idxmax())
    spread = int(stats_df.loc[target_dept, "date_spread"])

    ts = series_by_dept[target_dept]
    full_years = np.arange(int(ts.index.min()), int(ts.index.max()) + 1)
    ts = ts.reindex(full_years, fill_value=0)
    rolling_mean = ts.rolling(window=window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(
        ts.index,
        ts.values,
        color="#8C96A5",
        alpha=0.55,
        linewidth=0.8,
        label="Количество объектов в год",
    )
    ax.plot(
        rolling_mean.index,
        rolling_mean.values,
        color="#C44E52",
        linewidth=2.0,
        label=f"Скользящее среднее (окно {window} лет)",
    )
    ax.set_title(
        f"Временной график создания объектов: {target_dept} "
        f"(макс. разброс дат: {spread} лет)",
        fontweight="bold",
    )
    ax.set_xlabel("Год создания объекта (Object Begin Date)")
    ax.set_ylabel("Количество объектов")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()

    output_path = os.path.join(output_dir, "max_spread_timeline.png")

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    logger.debug("Временной график сохранён: %s", output_path)

def analyze(
    csv_path: str,
    output_dir: str,
    chunk_size: int = 25_000,
    window: int = 50,
) -> None:
    """
    Выполняет потоковый анализ коллекции музея
    и сохраняет результаты в виде графиков.

    Args:
        csv_path (str): Путь к файлу MetObjects.csv.
        output_dir (str): Директория для сохранения графиков.
        chunk_size (int): Количество строк в одном чанке.
        window (int): Размер окна скользящего среднего.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Файл {csv_path} не найден.")

    if chunk_size <= 0 or window <= 0:
        raise ValueError(
            "Размер чанка и окна должен быть больше нуля.",
        )

    os.makedirs(output_dir, exist_ok=True)

    logger.info("Начинается анализ данных музея.")

    logger.debug(
        "CSV: %s, размер чанка: %s, размер окна: %s",
        csv_path,
        chunk_size,
        window,
    )

    pipeline = aggregate_department_stats(
        compute_object_age(
            filter_valid_dates(
                read_csv_chunk(
                    csv_path,
                    chunk_size=chunk_size,
                ),
            ),
        ),
    )

    result = next(pipeline, None)

    if result is None:
        logger.warning("Нет данных для анализа.")
        return

    stats_df, series_by_dept = result

    if stats_df.empty:
        logger.warning("Нет данных для анализа.")
        return

    cols_to_show = [
        "count",
        "mean_age",
        "ci_95",
        "scatter_low",
        "scatter_high",
        "date_spread",
    ]

    logger.debug(
        "Результаты анализа по отделам музея:\n%s",
        stats_df[cols_to_show].round(2).to_string(),
    )

    plot_departments_age(
        stats_df,
        output_dir,
    )

    plot_max_spread_timeline(
        stats_df,
        series_by_dept,
        output_dir,
        window=window,
    )

    logger.info(
        "Анализ завершён. Обработано отделов: %s",
        len(stats_df),
    )

    logger.info("Графики сохранены в %s", output_dir)