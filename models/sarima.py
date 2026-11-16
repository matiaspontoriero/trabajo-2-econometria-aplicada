"""SARIMA con diferencia estacional y un indicador del cierre de 2020."""

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Orden elegido con validación temporal, sin usar 2025: ajuste hasta diciembre de
# 2023 y menor RMSE en 2024, dentro de los SARIMA con d=1, D=1, p,q <= 2 y P,Q <= 1.
# El indicador recoge el cierre hotelero; fuera de esos meses, también en 2025, vale 0.
ORDER = (0, 1, 1)
SEASONAL_ORDER = (0, 1, 0, 12)
COVID_START = "2020-03"
COVID_END = "2020-06"


def forecast(train: pd.Series, horizon: int = 12) -> pd.Series:
    """Estima el SARIMA sobre ``train`` y prevé los ``horizon`` meses siguientes.

    La estimación usa solo la muestra recibida. El indicador del cierre vale 1
    entre marzo y junio de 2020 y 0 en el horizonte, salvo que ese horizonte
    caiga sobre esos meses.
    """
    _validate_train(train, horizon)
    future_index = pd.period_range(train.index[-1] + 1, periods=horizon, freq="M")
    exog = _covid_exog(train.index)
    future_exog = _covid_exog(future_index)
    if float(exog["covid"].sum()) == 0:
        exog = None
        future_exog = None

    result = SARIMAX(
        train.astype(float),
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        exog=exog,
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False, maxiter=200)
    if not result.mle_retvals.get("converged", False):
        raise RuntimeError("El SARIMA no convergió.")

    predicted = result.get_forecast(steps=horizon, exog=future_exog).predicted_mean
    return pd.Series(predicted.to_numpy(dtype=float), index=future_index, name="prediccion")


def _covid_exog(index: pd.PeriodIndex) -> pd.DataFrame:
    shock = ((index >= COVID_START) & (index <= COVID_END)).astype(float)
    return pd.DataFrame({"covid": shock}, index=index)


def _validate_train(train: pd.Series, horizon: int) -> None:
    if horizon < 1:
        raise ValueError("El horizonte debe ser al menos 1.")
    if getattr(train.index, "freqstr", None) != "M" or len(train) < 24:
        raise ValueError("El SARIMA necesita una serie mensual de al menos 24 meses.")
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
    print(format_results("SARIMA", evaluate(test, predictions)))
