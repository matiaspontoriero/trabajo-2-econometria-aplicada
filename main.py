import pandas as pd

from config import DATA_PATH, HORIZON, RESULTS_DIR
from models.holt_winters import forecast as holt
from models.naive import forecast as naive
from models.sarima import forecast as sarima
from models.xgboost_model import forecast as xgboost
from utils.data_loader import load_data, split_sample
from utils.metrics import evaluate, format_results
from utils.plots import MONTHS, save_figures

MODELS = {
    "Naive": naive,
    "SARIMA": sarima,
    "Holt-Winters": holt,
    "XGBoost": xgboost,
}
DESCRIPTIONS = {
    "Naive": "repite el mismo mes del año anterior",
    "SARIMA": "diferencia estacional; cierre de 2020 aislado",
    "Holt-Winters": "tendencia amortiguada y estacionalidad",
    "XGBoost": "retardos, mes y tendencia",
}


def main():
    data = load_data(DATA_PATH)
    train, test = split_sample(data)
    _print_sample(train, test)

    predictions = {}
    metrics = {}
    for name, model in MODELS.items():
        predictions[name] = model(train.copy(), horizon=HORIZON)
        metrics[name] = evaluate(test, predictions[name])
        print(format_results(name, metrics[name]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    forecasts_path = RESULTS_DIR / "previsiones_2025.csv"
    errors_path = RESULTS_DIR / "errores_2025.csv"
    metrics_path = RESULTS_DIR / "metricas.csv"
    _save_forecasts(test, predictions, forecasts_path)
    _save_errors(test, predictions, errors_path)
    _save_metrics(metrics, metrics_path)
    figures = save_figures(data, train, test, predictions, metrics, DESCRIPTIONS, RESULTS_DIR)

    print()
    _print_ranking(metrics)
    print()
    print(f"Tablas: {forecasts_path.name}, {errors_path.name}, {metrics_path.name}")
    print("Gráficos: " + ", ".join(path.name for path in figures))
    print(f"Guardados en {RESULTS_DIR}")


def _print_sample(train, test) -> None:
    monthly = train.groupby(train.index.month).mean()
    peak = MONTHS[int(monthly.idxmax()) - 1]
    trough = MONTHS[int(monthly.idxmin()) - 1]
    print(
        f"Entrenamiento: {len(train)} meses, de {train.index[0]} a {train.index[-1]}. "
        f"Evaluación: {len(test)} meses de 2025."
    )
    print(
        f"Media de entrenamiento: {train.mean():.0f} pernoctaciones. "
        f"Mes más alto: {peak}. Mes más bajo: {trough}."
    )
    print(f"Abril de 2020: {train.loc['2020-04']:.0f} pernoctaciones.")
    print()


def _print_ranking(metrics: dict[str, dict[str, float]]) -> None:
    print("Menor error por criterio:")
    formats = {"MAE": "{:.0f}", "RMSE": "{:.0f}", "MAPE": "{:.3f}%"}
    for criterion, template in formats.items():
        winner = min(metrics, key=lambda name: metrics[name][criterion])
        value = template.format(metrics[winner][criterion])
        print(f"  {criterion}: {winner} ({value})")


def _save_forecasts(test, predictions, path) -> None:
    frame = _forecast_frame(test, predictions)
    frame.to_csv(path, float_format="%.2f")


def _save_errors(test, predictions, path) -> None:
    frame = _forecast_frame(test, predictions)
    errors = pd.DataFrame(index=frame.index)
    for name in predictions:
        errors[f"error_{name}"] = frame[name] - frame["real"]
        errors[f"error_pct_{name}"] = errors[f"error_{name}"] / frame["real"] * 100
    errors.to_csv(path, float_format="%.4f")


def _save_metrics(metrics, path) -> None:
    frame = pd.DataFrame(metrics).T.loc[:, ["MAE", "RMSE", "MAPE"]]
    frame.index.name = "modelo"
    frame.to_csv(path, float_format="%.6f")


def _forecast_frame(test, predictions):
    frame = pd.DataFrame({"real": test.astype(float)})
    for name, predicted in predictions.items():
        frame[name] = predicted.astype(float)
    frame.index = frame.index.astype(str)
    frame.index.name = "fecha"
    return frame


if __name__ == "__main__":
    main()
