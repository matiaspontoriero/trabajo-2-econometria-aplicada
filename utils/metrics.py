"""Errores de previsión fuera de muestra."""

import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)


def evaluate(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Calcula MAE, RMSE y MAPE sobre el mismo periodo.

    MAPE se devuelve en porcentaje. No está definido si alguna observación real es cero.
    """
    if not actual.index.equals(predicted.index):
        raise ValueError(
            "El índice de las predicciones no coincide con el de la muestra de evaluación."
        )
    y = actual.astype(float)
    yhat = predicted.astype(float)
    if y.isna().any() or yhat.isna().any():
        raise ValueError("Hay valores vacíos en la evaluación o en las predicciones.")
    if (y == 0).any():
        raise ValueError("MAPE no está definido cuando alguna observación real es cero.")

    return {
        "MAE": float(mean_absolute_error(y, yhat)),
        "RMSE": float(root_mean_squared_error(y, yhat)),
        "MAPE": float(mean_absolute_percentage_error(y, yhat) * 100),
    }


def format_results(name: str, results: dict[str, float]) -> str:
    """Formatea las tres métricas para imprimirlas."""
    return (
        f"{name}: MAE={results['MAE']:.0f}  "
        f"RMSE={results['RMSE']:.0f}  "
        f"MAPE={results['MAPE']:.2f}%"
    )
