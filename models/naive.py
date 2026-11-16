"""Modelo naive estacional: el mismo mes del año anterior."""

import pandas as pd


def forecast(train: pd.Series, horizon: int = 12) -> pd.Series:
    """Prevé repitiendo el último ciclo estacional observado.

    Para cada mes futuro usa el valor del mismo mes doce periodos atrás.
    Con la muestra de este trabajo, la previsión de 2025 reproduce 2024.
    """
    if horizon < 1:
        raise ValueError("El horizonte debe ser al menos 1.")
    if getattr(train.index, "freqstr", None) != "M" or len(train) < 12:
        raise ValueError("El naive estacional necesita una serie mensual de al menos 12 meses.")

    expected = pd.period_range(train.index.min(), train.index.max(), freq="M")
    if not train.index.equals(expected):
        raise ValueError("El entrenamiento no es una serie mensual continua.")

    future_index = pd.period_range(train.index[-1] + 1, periods=horizon, freq="M")
    values = [float(train.iloc[-12 + (step % 12)]) for step in range(horizon)]
    return pd.Series(values, index=future_index, name="prediccion")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from config import HORIZON
    from utils.data_loader import load_data, split_sample
    from utils.metrics import evaluate, format_results

    train, test = split_sample(load_data())
    predictions = forecast(train.copy(), horizon=HORIZON)
    print(format_results("Naive", evaluate(test, predictions)))
