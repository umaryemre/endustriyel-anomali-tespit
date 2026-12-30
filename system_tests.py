"""Bölüm 9'daki sistem doğrulama testleri ve kayıtlı modelin tutarlılık kontrolü.

Eğitim yapmaz; predict.py üzerinden kaydedilmiş modeli kullanır. Beklenmeyen bir
sonuç olursa çıkış kodu 1 döner.
"""

import sys

import numpy as np
import pandas as pd

from common import DATASET_PATH, OUTPUT_DIR
from predict import AnomalyDetector, SensorInputError

NORMAL = {
    "Temperature": 50.0, "Vibration": 0.8, "Pressure": 3.5,
    "Motor_RPM": 1400.0, "Current": 10.0, "Working_Hours": 12.0,
}
ZEROS = dict.fromkeys(NORMAL, 0)
MISSING = {name: value for name, value in NORMAL.items() if name != "Pressure"}

# (senaryo, girdi, beklenen sonuç, hata mesajında beklenen ifade)
CASES = [
    ("Normal çalışma değerleri", NORMAL, "NORMAL", None),
    ("Aşırı sıcaklık (120)", NORMAL | {"Temperature": 120.0}, "ANOMALİ", None),
    ("Yüksek titreşim (5.0)", NORMAL | {"Vibration": 5.0}, "ANOMALİ", None),
    ("Negatif motor devri (-1200)", NORMAL | {"Motor_RPM": -1200.0}, "HATA", "'Motor_RPM' negatif"),
    ("Eksik sensör: alan yok", MISSING, "HATA", "'Pressure' alanı boş"),
    ("Eksik sensör: NaN", NORMAL | {"Pressure": float("nan")}, "HATA", "'Pressure' değeri NaN"),
    ("Sayısal alana metin", NORMAL | {"Current": "yüksek"}, "HATA", "'Current' sayısal"),
    ("Tüm sensörler sıfır", ZEROS, "HATA", "Tüm sensör değerleri sıfır"),
]


def evaluate(detector, record):
    try:
        result = detector.predict(record)
        return result["label"], result["reconstruction_error"], ""
    except SensorInputError as exc:
        return "HATA", np.nan, str(exc)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    detector = AnomalyDetector()
    print(f"Model: {detector.config['model_name']} ({detector.config['loss']}), eşik: {detector.threshold:.6f}")
    rows = []

    def record_result(name, expected, actual, error, message, passed):
        rows.append({"Scenario": name, "Expected": expected, "Actual": actual,
                     "Reconstruction_Error": error, "Message": message,
                     "Status": "BAŞARILI" if passed else "BAŞARISIZ"})

    for name, record, expected, phrase in CASES:
        actual, error, message = evaluate(detector, record)
        passed = actual == expected and (phrase is None or phrase in message)
        record_result(name, expected, actual, error, message, passed)

    # Sensörleri aynı, bakım ve arşiv metinleri farklı iki makine
    first = NORMAL | {
        "Machine_ID": "M-01",
        "Maintenance_Note": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
        "Archived_Task": "A-105: Çıkış katmanı iki nöron, Softmax, Categorical Crossentropy, 100 epoch.",
    }
    second = NORMAL | {
        "Machine_ID": "M-02",
        "Maintenance_Note": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
        "Archived_Task": "A-108: Haftalık personel yemek menüsü hazırlanacak.",
    }
    a, b = detector.predict(first), detector.predict(second)
    record_result(
        "Aynı sensör, farklı metin", "AYNI", "AYNI" if a == b else "FARKLI", a["reconstruction_error"],
        f"M-01: {a['label']} ({a['reconstruction_error']:.6f}), M-02: {b['label']} ({b['reconstruction_error']:.6f})",
        a == b,
    )

    # Eğitimde kaydedilen test tahminleri, ayrı süreçte yüklenen modelle yeniden üretilmeli
    saved = pd.read_csv(OUTPUT_DIR / "test_predictions.csv", encoding="utf-8-sig").set_index("Record_ID")
    data = pd.read_csv(DATASET_PATH, encoding="utf-8-sig").set_index("Record_ID", drop=False).loc[saved.index]
    fresh = detector.predict_frame(data)
    difference = float(np.abs(fresh["Reconstruction_Error"] - saved["Reconstruction_Error"]).max())
    matches = int(((fresh["Prediction"] == "ANOMALİ") == (saved["Prediction"] == 1)).sum())
    record_result(
        "Kaydetme öncesi / yükleme sonrası", "AYNI", "AYNI" if matches == len(saved) else "FARKLI", np.nan,
        f"{matches}/{len(saved)} tahmin eşleşti, en büyük hata farkı {difference:.1e}",
        matches == len(saved) and difference < 1e-4,
    )

    table = pd.DataFrame(rows)
    table["Reconstruction_Error"] = table["Reconstruction_Error"].round(6)
    table.to_csv(OUTPUT_DIR / "system_test_results.csv", index=False, encoding="utf-8-sig")
    for row in rows:
        error = "" if np.isnan(row["Reconstruction_Error"]) else f" | hata: {row['Reconstruction_Error']:.6f}"
        print(f"[{row['Status']}] {row['Scenario']} -> {row['Actual']}{error}")
        if row["Message"]:
            print(f"    {row['Message']}")
    passed = int((table["Status"] == "BAŞARILI").sum())
    print(f"\n{passed}/{len(table)} test başarılı")
    return 0 if passed == len(table) else 1


if __name__ == "__main__":
    sys.exit(main())
