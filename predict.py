"""Kaydedilmiş modelle, yeniden eğitim yapmadan anomali tahmini.

Örnekler:
    python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --motor_rpm 1400 --current 10 --working_hours 12
    python predict.py --csv factory_dataset.csv --output tahminler.csv
"""

import argparse
import json
import math
import sys

import joblib
import numpy as np
import pandas as pd

from common import CONFIG_PATH, FEATURES, MODEL_PATH, SCALER_PATH, reconstruction_error

import keras  # common.py arka ucu seçtikten sonra yüklenmelidir


class SensorInputError(ValueError):
    """Geçersiz sensör girişi için kontrollü hata."""


def validate_record(record):
    """Kaydı doğrular ve model sırasındaki sayısal değerleri döndürür.

    Sensör dışındaki alanlar (bakım notu, arşiv metni, kimlikler) okunmaz.
    """
    values = []
    for name in FEATURES:
        raw = record.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise SensorInputError(f"Eksik sensör bilgisi: '{name}' alanı boş veya gönderilmemiş.")
        if isinstance(raw, (bool, np.bool_)):
            raise SensorInputError(f"Geçersiz veri türü: '{name}' sayısal olmalıdır, gelen değer: {raw!r}.")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise SensorInputError(
                f"Geçersiz veri türü: '{name}' sayısal olmalıdır, gelen değer: {raw!r}."
            ) from None
        if math.isnan(value):
            raise SensorInputError(f"Eksik sensör bilgisi: '{name}' değeri NaN.")
        if math.isinf(value):
            raise SensorInputError(f"Geçersiz değer: '{name}' sonsuz olamaz.")
        values.append(value)

    if all(value == 0 for value in values):
        raise SensorInputError(
            "Tüm sensör değerleri sıfır: sensör bağlantısı veya veri aktarımı kontrol edilmelidir."
        )
    for name, value in zip(FEATURES, values):
        # Sıcaklık (°C) fiziksel olarak negatif olabilir, diğer ölçümler olamaz.
        if name != "Temperature" and value < 0:
            raise SensorInputError(f"Geçersiz değer: '{name}' negatif olamaz, gelen değer: {value:g}.")
    if values[FEATURES.index("Working_Hours")] > 24:
        raise SensorInputError("Geçersiz değer: 'Working_Hours' 24 saatten büyük olamaz.")
    return values


class AnomalyDetector:
    """Kaydedilen model, ölçekleyici ve eşik değerini yükleyip tahmin yapar."""

    def __init__(self, model_path=MODEL_PATH, scaler_path=SCALER_PATH, config_path=CONFIG_PATH):
        for path in (model_path, scaler_path, config_path):
            if not path.exists():
                raise FileNotFoundError(f"{path.name} bulunamadı. Önce 'python train.py' çalıştırılmalıdır.")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if self.config["features"] != FEATURES:
            raise ValueError("config.json içindeki özellik sırası kodla uyuşmuyor.")
        self.threshold = float(self.config["threshold"])
        self.scaler = joblib.load(scaler_path)
        self.model = keras.models.load_model(model_path)

    def scores(self, values):
        frame = pd.DataFrame(values, columns=FEATURES, dtype="float64")
        scaled = self.scaler.transform(frame).astype("float32")
        return reconstruction_error(self.model, scaled)

    def predict(self, record):
        """Tek kayıt için tahmin; geçersiz girişte SensorInputError fırlatır."""
        error = float(self.scores([validate_record(record)])[0])
        is_anomaly = error > self.threshold
        return {
            "is_anomaly": is_anomaly,
            "label": "ANOMALİ" if is_anomaly else "NORMAL",
            "reconstruction_error": error,
            "threshold": self.threshold,
        }

    def predict_frame(self, frame):
        """Çok sayıda kayıt; geçersiz satırlar durdurmaz, hata mesajıyla işaretlenir."""
        result = pd.DataFrame(index=frame.index)
        if "Record_ID" in frame:
            result["Record_ID"] = frame["Record_ID"]
        result["Prediction"] = "GEÇERSİZ"
        result["Reconstruction_Error"] = np.nan
        result["Message"] = ""
        valid_index, valid_values = [], []
        for index, record in zip(frame.index, frame.to_dict("records")):
            try:
                valid_values.append(validate_record(record))
                valid_index.append(index)
            except SensorInputError as exc:
                result.loc[index, "Message"] = str(exc)
        if valid_values:
            errors = self.scores(valid_values)
            result.loc[valid_index, "Reconstruction_Error"] = errors
            result.loc[valid_index, "Prediction"] = np.where(errors > self.threshold, "ANOMALİ", "NORMAL")
        return result


def main():
    # Windows konsolunda veya çıktı yönlendirmede Türkçe karakter hatasını önler.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Endüstriyel makine anomali tahmini")
    parser.add_argument("--csv", help="Toplu tahmin için sensör sütunlarını içeren CSV dosyası")
    parser.add_argument("--output", help="Toplu tahmin sonucunun yazılacağı CSV dosyası")
    for name in FEATURES:
        # Değer metin olarak alınır; türü validate_record denetler.
        parser.add_argument(f"--{name.lower()}", dest=name, help=f"{name} sensör değeri")
    args = parser.parse_args()

    try:
        if args.csv:
            result = AnomalyDetector().predict_frame(pd.read_csv(args.csv, encoding="utf-8-sig"))
            print(result["Prediction"].value_counts().to_string())
            if args.output:
                result.to_csv(args.output, index=False, encoding="utf-8-sig")
                print(f"Sonuçlar kaydedildi: {args.output}")
            else:
                print(result.head(10).to_string(index=False))
            return 0
        record = {name: getattr(args, name) for name in FEATURES}
        if all(value is None for value in record.values()):
            parser.print_help()
            return 2
        validate_record(record)  # model yüklenmeden önce hızlı denetim
        result = AnomalyDetector().predict(record)
        print(f"Sonuç                    : {result['label']}")
        print(f"Yeniden oluşturma hatası : {result['reconstruction_error']:.6f}")
        print(f"Eşik değeri              : {result['threshold']:.6f}")
        return 0
    except (SensorInputError, FileNotFoundError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
