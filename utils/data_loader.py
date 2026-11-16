"""Carga y validación de la serie mensual de pernoctaciones."""

from pathlib import Path

import pandas as pd

from config import (
    DATA_PATH,
    HORIZON,
    RAW_DATA_PATH,
    SAMPLE_END,
    SAMPLE_START,
    TEST_END,
    TEST_START,
    TRAIN_END,
)


def load_data(path: str | Path | None = None) -> pd.Series:
    """Devuelve la serie nacional mensual lista para modelizar.

    Si ``data/pernoctaciones.csv`` está vacío, lo construye desde el archivo
    original del INE.
    """
    path = DATA_PATH if path is None else Path(path)
    if _is_empty(path):
        if path.resolve() != DATA_PATH.resolve():
            raise FileNotFoundError(f"No hay una serie preparada en {path}.")
        return build_pernoctaciones()
    return _read_series(path)


def build_pernoctaciones(
    raw_path: str | Path = RAW_DATA_PATH,
    output_path: str | Path = DATA_PATH,
) -> pd.Series:
    """Extrae las pernoctaciones hoteleras nacionales y guarda la serie limpia."""
    raw_path = Path(raw_path)
    output_path = Path(output_path)
    frame = pd.read_csv(raw_path, sep=";", encoding="utf-8-sig", dtype=str)

    national = frame[
        frame["Totales Territoriales"].eq("Total Nacional")
        & frame["Comunidades y Ciudades Autónomas"].fillna("").eq("")
        & frame["Provincias"].fillna("").eq("")
        & frame["Viajeros y pernoctaciones"].eq("Pernoctaciones")
        & frame["Residencia: Nivel 2"].fillna("").eq("")
    ].copy()

    national = national.loc[national["Periodo"].between("2007M01", "2025M12")]
    national["fecha"] = pd.PeriodIndex(
        national["Periodo"].str.replace("M", "-", regex=False),
        freq="M",
    )
    national["pernoctaciones"] = national["Total"].map(_parse_total)

    series = national.set_index("fecha")["pernoctaciones"].astype(float).sort_index()
    series.index.name = "fecha"
    series.name = "pernoctaciones"
    _validate_series(series)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "fecha": series.index.strftime("%Y-%m"),
            "pernoctaciones": series.astype("int64").to_numpy(),
        }
    ).to_csv(output_path, index=False)
    return series


def split_sample(data: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Separa entrenamiento (hasta diciembre de 2024) y evaluación (2025)."""
    sample = data.loc[SAMPLE_START:SAMPLE_END]
    train = sample.loc[:TRAIN_END].copy()
    test = sample.loc[TEST_START:TEST_END].copy()

    if str(train.index[-1]) != TRAIN_END:
        raise ValueError("El entrenamiento no termina en diciembre de 2024.")
    if str(test.index[0]) != TEST_START or str(test.index[-1]) != TEST_END:
        raise ValueError("La muestra de evaluación no cubre el año 2025 completo.")
    if len(test) != HORIZON:
        raise ValueError(
            f"La muestra de evaluación debe tener {HORIZON} meses y tiene {len(test)}."
        )
    if train.index.max() >= test.index.min():
        raise ValueError("El entrenamiento se solapa con el periodo de evaluación.")
    return train, test


def _read_series(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    expected = ["fecha", "pernoctaciones"]
    if list(frame.columns) != expected:
        raise ValueError(
            "pernoctaciones.csv debe tener las columnas fecha y pernoctaciones."
        )
    frame["fecha"] = pd.PeriodIndex(frame["fecha"], freq="M")
    series = frame.set_index("fecha")["pernoctaciones"].astype(float).sort_index()
    series.index.name = "fecha"
    series.name = "pernoctaciones"
    _validate_series(series)
    return series


def _validate_series(series: pd.Series) -> None:
    expected_index = pd.period_range(SAMPLE_START, SAMPLE_END, freq="M")
    if not series.index.equals(expected_index):
        raise ValueError(
            "La serie debe ser mensual y continua, de enero de 2007 a diciembre de 2025."
        )
    if series.isna().any() or (series < 0).any():
        raise ValueError("Hay pernoctaciones vacías o negativas.")
    if series.loc["2020-04"] != 0:
        raise ValueError(
            "Abril de 2020 debería registrar 0 pernoctaciones. Revisa el parseo del CSV."
        )


def _parse_total(value: str) -> int:
    text = str(value).strip().replace(".", "")
    if not text.lstrip("-").isdigit():
        raise ValueError(f"Valor de pernoctaciones no numérico: {value!r}")
    return int(text)


def _is_empty(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return True
    return path.read_text(encoding="utf-8").strip() == ""
