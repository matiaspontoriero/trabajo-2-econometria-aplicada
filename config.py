"""Fechas, rutas y parámetros comunes del trabajo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

RAW_DATA_PATH = ROOT / "data" / "2074.csv"
DATA_PATH = ROOT / "data" / "pernoctaciones.csv"
RESULTS_DIR = ROOT / "results"

# Muestra del trabajo. 2026 queda fuera: el archivo del INE llega solo hasta septiembre.
SAMPLE_START = "2007-01"
SAMPLE_END = "2025-12"
TRAIN_END = "2024-12"
TEST_START = "2025-01"
TEST_END = "2025-12"

HORIZON = 12
SEASONAL_PERIOD = 12
