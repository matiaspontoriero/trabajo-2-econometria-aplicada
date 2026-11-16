"""Gráficos de la serie, las previsiones y la comparación de modelos."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

MONTHS = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
COLORS = {
    "Naive": "#4C78A8",
    "SARIMA": "#F58518",
    "Holt-Winters": "#54A24B",
    "XGBoost": "#E45756",
}
CRITERIA = ("MAE", "RMSE", "MAPE")


def save_figures(series, train, test, predictions, metrics, descriptions, directory) -> list[Path]:
    """Guarda los gráficos del trabajo y devuelve sus rutas."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _configure()
    figures = {
        "serie_historica.png": lambda path: plot_history(series, path),
        "perfil_estacional.png": lambda path: plot_seasonal_profile(train, path),
        "previsiones_2025.png": lambda path: plot_forecasts(test, predictions, path),
        "previsiones_por_modelo.png": lambda path: plot_model_panels(
            train, test, predictions, metrics, descriptions, path
        ),
        "errores_2025.png": lambda path: plot_errors(test, predictions, path),
        "metricas.png": lambda path: plot_metrics(metrics, path),
    }
    paths = []
    for name, draw in figures.items():
        path = directory / name
        draw(path)
        paths.append(path)
    return paths


def plot_history(series: pd.Series, path: Path) -> None:
    """Dibuja la serie mensual y marca el cierre de 2020 y el año de evaluación."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    dates = series.index.to_timestamp()
    ax.plot(dates, series.to_numpy(dtype=float) / 1e6, color="#222222", linewidth=1.3, label="Pernoctaciones")
    ax.axvspan(
        pd.Timestamp("2020-03-01"),
        pd.Timestamp("2020-06-30"),
        color="#f4c7c3",
        label="Cierre, marzo-junio 2020",
    )
    ax.axvline(pd.Timestamp("2025-01-01"), color="#4C78A8", linestyle="--", linewidth=1.1, label="Evaluación 2025")
    ax.set_title("Pernoctaciones hoteleras mensuales en España")
    ax.set_ylabel("Millones")
    ax.legend(frameon=False)
    _save(fig, path)


def plot_seasonal_profile(train: pd.Series, path: Path) -> None:
    """Compara el perfil mensual anterior al cierre con el de la recuperación."""
    pre = _month_mean(train.loc["2007-01":"2019-12"])
    post = _month_mean(train.loc["2022-01":"2024-12"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(range(1, 13), pre / 1e6, marker="o", color="#4C78A8", label="Media 2007-2019")
    ax.plot(range(1, 13), post / 1e6, marker="o", color="#F58518", label="Media 2022-2024")
    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_title("Perfil estacional del entrenamiento")
    ax.set_ylabel("Millones de pernoctaciones")
    ax.legend(frameon=False)
    _save(fig, path)


def plot_forecasts(test: pd.Series, predictions: dict[str, pd.Series], path: Path) -> None:
    """Superpone el valor real de 2025 y la previsión de cada modelo."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(MONTHS, test.to_numpy(dtype=float) / 1e6, color="#222222", marker="o", linewidth=2.2, label="Real 2025")
    for name, predicted in predictions.items():
        ax.plot(
            MONTHS,
            predicted.to_numpy(dtype=float) / 1e6,
            color=COLORS[name],
            marker="o",
            linewidth=1.4,
            linestyle="--" if name == "Naive" else "-",
            label=name,
        )
    ax.set_title("Previsiones de 2025 y valor real")
    ax.set_ylabel("Millones de pernoctaciones")
    ax.legend(frameon=False, ncol=3)
    _save(fig, path)


def plot_model_panels(train, test, predictions, metrics, descriptions, path: Path) -> None:
    """Muestra cada previsión junto con los tres años anteriores."""
    actual = pd.concat([train.loc["2023-01":], test])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), sharex=True, sharey=True)
    for ax, (name, predicted) in zip(axes.ravel(), predictions.items()):
        ax.plot(actual.index.to_timestamp(), actual.to_numpy(dtype=float) / 1e6, color="#222222", label="Real")
        ax.plot(
            predicted.index.to_timestamp(),
            predicted.to_numpy(dtype=float) / 1e6,
            color=COLORS[name],
            marker="o",
            label="Previsión",
        )
        ax.axvline(pd.Timestamp("2025-01-01"), color="#888888", linestyle="--", linewidth=0.9)
        result = metrics[name]
        ax.set_title(
            f"{name}\n{descriptions[name]}\n"
            f"MAE {result['MAE'] / 1e6:.2f} mill. · MAPE {result['MAPE']:.2f}%",
            fontsize=9,
        )
        ax.set_ylabel("Millones")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=30)
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Cada modelo frente a la serie real")
    fig.subplots_adjust(hspace=0.62, wspace=0.16)
    _save(fig, path)


def plot_errors(test: pd.Series, predictions: dict[str, pd.Series], path: Path) -> None:
    """Dibuja el error porcentual de cada mes. Un valor positivo es una sobreprevisión."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axhline(0, color="#222222", linewidth=0.8)
    for name, predicted in predictions.items():
        error = (predicted.to_numpy(dtype=float) - test.to_numpy(dtype=float)) / test.to_numpy(dtype=float) * 100
        ax.plot(
            MONTHS,
            error,
            color=COLORS[name],
            marker="o",
            linestyle="--" if name == "Naive" else "-",
            label=name,
        )
    ax.set_title("Error porcentual en 2025")
    ax.set_ylabel("Error (%)")
    ax.legend(frameon=False, ncol=4)
    _save(fig, path)


def plot_metrics(metrics: dict[str, dict[str, float]], path: Path) -> None:
    """Compara MAE, RMSE y MAPE. El borde negro marca el menor error de cada criterio."""
    frame = pd.DataFrame(metrics).T.loc[:, CRITERIA]
    scales = {"MAE": 1e6, "RMSE": 1e6, "MAPE": 1}
    titles = {"MAE": "MAE (millones)", "RMSE": "RMSE (millones)", "MAPE": "MAPE (%)"}
    winners = [f"{criterion} {_winner(frame, criterion)}" for criterion in CRITERIA]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, criterion in zip(axes, CRITERIA):
        values = frame[criterion] / scales[criterion]
        bars = ax.barh(values.index, values.to_numpy(), color=[COLORS[name] for name in values.index])
        best = values.idxmin()
        for name, bar in zip(values.index, bars):
            if name == best:
                bar.set_edgecolor("black")
                bar.set_linewidth(1.6)
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {values[name]:.2f}", va="center")
        ax.invert_yaxis()
        ax.set_xlim(0, values.max() * 1.28)
        ax.set_title(titles[criterion])
    fig.suptitle("Menor error por criterio: " + " · ".join(winners), y=1.04)
    _save(fig, path)


def _month_mean(series: pd.Series) -> pd.Series:
    return series.groupby(series.index.month).mean()


def _winner(frame: pd.DataFrame, criterion: str) -> str:
    return str(frame[criterion].idxmin())


def _configure() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
