"""Bütün betiklerin paylaştığı sabitler ve yardımcı fonksiyonlar."""

import importlib.util
import os
from pathlib import Path

import numpy as np

# Keras 3 birden fazla arka uçla çalışır. Kullanıcı KERAS_BACKEND tanımlamadıysa
# kurulu olan ilk arka uç seçilir (TensorFlow yoksa JAX, o da yoksa PyTorch).
if "KERAS_BACKEND" not in os.environ:
    for _module in ("tensorflow", "jax", "torch"):
        if importlib.util.find_spec(_module):
            os.environ["KERAS_BACKEND"] = _module
            break

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "factory_dataset.csv"
SCENARIO_PATH = ROOT / "failure_scenarios.csv"
MODEL_PATH = ROOT / "anomaly_model.keras"
SCALER_PATH = ROOT / "scaler.joblib"
CONFIG_PATH = ROOT / "config.json"
RESULTS_PATH = ROOT / "results.csv"
OUTPUT_DIR = ROOT / "outputs"
PLOT_DIR = ROOT / "plots"

SEED = 42

# Quiz dokümanındaki normal çalışma aralıkları.
NORMAL_RANGES = {
    "Temperature": (35.0, 65.0),
    "Vibration": (0.1, 1.5),
    "Pressure": (2.0, 5.0),
    "Motor_RPM": (1000.0, 1800.0),
    "Current": (5.0, 15.0),
    "Working_Hours": (1.0, 24.0),
}
FEATURES = list(NORMAL_RANGES)

# Model dışında bırakılan sütunlar ve gerekçeleri.
EXCLUDED_COLUMNS = {
    "Record_ID": "Yalnızca satır numarasıdır; makinenin fiziksel durumu hakkında bilgi taşımaz.",
    "Machine_ID": "Kimlik bilgisidir; model arızayı değil makinenin adını ezberleyebilir.",
    "Is_Anomaly": "Etikettir; girdi olursa veri sızıntısı oluşur. Yalnızca ayırma ve değerlendirmede kullanılır.",
    "Maintenance_Note": "Serbest metindir, sensör ölçümü değildir; güncel model yalnızca sensörlerden öğrenmelidir.",
    "Archived_Task": "Eski ve ilgisiz projelerin metinleridir; bu projenin gereksinimi veya verisi değildir.",
}


def reconstruction_error(model, x_scaled):
    """Üç model için ortak ölçüt: ölçeklenmiş uzayda kayıt başına ortalama kare hata."""
    reconstructed = np.asarray(model.predict(x_scaled, batch_size=256, verbose=0))
    return np.mean(np.square(x_scaled - reconstructed), axis=1)
