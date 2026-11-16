"""Holt-Winters aditivo con tendencia amortiguada."""

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Especificación elegida con validación temporal, sin usar 2025: ajuste hasta
# diciembre de 2023 y menor RMSE en 2024. La estacionalidad es aditiva porque
# abril de 2020 vale cero y el modelo multiplicativo no admite ceros. La
# estimación empieza en enero de 2022 para que ese cierre no entre en los
# factores estacionales.
ESTIMATION_START = "2022-01"
TREND = "add"
DAMPED_TREND = True
SEASONAL = "add"
SEASONAL_PERIODS = 12


def forecast(train: pd.Series, horizon: int = 12) -> pd.Series:
    """Estima Holt-Winters sobre ``train`` y prevé los ``horizon`` meses siguientes.

    Solo entran en la estimación los meses desde enero de 2022 que estén en
    ``train``. El horizonte no usa observaciones posteriores al final de ``train``.
    """
    _validate_train(train, horizon)
    sample = _estimation_sample(train)
    future_index = pd.period_range(train.index[-1] + 1, periods=horizon, freq="M")

    result = ExponentialSmoothing(
        sample,
        trend=TREND,
        damped_trend=DAMPED_TREND,
        seasonal=SEASONAL,
        seasonal_periods=SEASONAL_PERIODS,
        initialization_method="estimated",
    ).fit(optimized=True)
    if not result.mle_retvals.get("success", False):
        raise RuntimeError("Holt-Winters no convergió.")

    predicted = result.forecast(horizon)
    return pd.Series(predicted.to_numpy(dtype=float), index=future_index, name="prediccion")


def _estimation_sample(train: pd.Series) -> pd.Series:
    start = pd.Period(ESTIMATION_START, freq="M")
    sample = train.loc[start:] if train.index.min() <= start else train
    if len(sample) < SEASONAL_PERIODS * 2:
        raise ValueError(
            "Holt-Winters necesita al menos 24 meses desde enero de 2022."
        )
    return sample.astype(float)


def _validate_train(train: pd.Series, horizon: int) -> None:
    if horizon < 1:
        raise ValueError("El horizonte debe ser al menos 1.")
    if getattr(train.index, "freqstr", None) != "M" or len(train) < SEASONAL_PERIODS * 2:
        raise ValueError("Holt-Winters necesita una serie mensual de al menos 24 meses.")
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
    print(format_results("Holt-Winters", evaluate(test, predictions)))
