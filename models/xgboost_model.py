"""XGBoost con mes, tendencia y retardos de la serie."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# Hiperparámetros elegidos con validación temporal, sin usar 2025: ajuste hasta
# diciembre de 2023 y menor RMSE de la previsión recursiva de 2024.
# Marzo-junio de 2020 no se usan como meses a predecir, para que el cierre no se
# aprenda como un mes normal. En el horizonte, cada paso usa la predicción
# anterior y nunca el valor real futuro.
N_ESTIMATORS = 300
MAX_DEPTH = 2
LEARNING_RATE = 0.1
MIN_CHILD_WEIGHT = 5
SUBSAMPLE = 0.9
FEATURES = ["lag_1", "lag_12", "month_sin", "month_cos", "trend"]
COVID_START = pd.Period("2020-03", freq="M")
COVID_END = pd.Period("2020-06", freq="M")


def forecast(train: pd.Series, horizon: int = 12) -> pd.Series:
    """Estima XGBoost sobre ``train`` y prevé ``horizon`` meses de forma recursiva."""
    _validate_train(train, horizon)
    history = train.astype(float)
    origin = history.index.min()
    features, target = _supervised(history, origin)
    model = XGBRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        min_child_weight=MIN_CHILD_WEIGHT,
        subsample=SUBSAMPLE,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(features, target)

    extended = history.copy()
    predicted = []
    for _ in range(horizon):
        date = extended.index[-1] + 1
        row = pd.DataFrame([_feature_row(extended, date, origin)])[FEATURES]
        value = float(model.predict(row)[0])
        extended.loc[date] = value
        predicted.append(value)

    future_index = pd.period_range(history.index[-1] + 1, periods=horizon, freq="M")
    return pd.Series(predicted, index=future_index, name="prediccion")


def _supervised(history: pd.Series, origin: pd.Period) -> tuple[pd.DataFrame, pd.Series]:
    start = origin + 12
    dates = [
        date
        for date in history.loc[start:].index
        if not COVID_START <= date <= COVID_END
    ]
    if len(dates) < 24:
        raise ValueError("XGBoost no tiene suficientes meses para estimar.")
    frame = pd.DataFrame(
        [_feature_row(history, date, origin) for date in dates],
        index=pd.PeriodIndex(dates, freq="M"),
    )
    return frame[FEATURES], history.loc[frame.index]


def _feature_row(history: pd.Series, date: pd.Period, origin: pd.Period) -> dict[str, float]:
    angle = 2 * np.pi * date.month / 12
    return {
        "lag_1": float(history.loc[date - 1]),
        "lag_12": float(history.loc[date - 12]),
        "month_sin": float(np.sin(angle)),
        "month_cos": float(np.cos(angle)),
        "trend": float((date - origin).n),
    }


def _validate_train(train: pd.Series, horizon: int) -> None:
    if horizon < 1:
        raise ValueError("El horizonte debe ser al menos 1.")
    if getattr(train.index, "freqstr", None) != "M" or len(train) < 24:
        raise ValueError("XGBoost necesita una serie mensual de al menos 24 meses.")
    expected = pd.period_range(train.index.min(), train.index.max(), freq="M")
    if not train.index.equals(expected):
        raise ValueError("El entrenamiento no es una serie mensual continua.")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from config import HORIZON
    from utils.data_loader import load_data, split_sample
    from utils.metrics import evaluate, format_results

    train, test = split_sample(load_data())
    predictions = forecast(train.copy(), horizon=HORIZON)
    print(format_results("XGBoost", evaluate(test, predictions)))
