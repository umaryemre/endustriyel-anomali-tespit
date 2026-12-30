"""1.500 normal ve 150 anomalili kayıttan oluşan sentetik fabrika verisini üretir.

Normal kayıtlarda sensörler birbirinden bağımsız değildir: motor yükü, mekanik
aşınma ve çalışma süresi olmak üzere üç gizli etken bütün sensörleri birlikte
belirler. Autoencoder'ın öğrendiği "normal davranış" bu ilişkidir.
"""

import numpy as np
import pandas as pd

from common import DATASET_PATH, FEATURES, NORMAL_RANGES, SCENARIO_PATH, SEED

N_NORMAL = 1500
# Toplam 150 anomali, beş farklı arıza senaryosu.
SCENARIOS = {
    "Asiri_Isinma": 30,
    "Rulman_Arizasi": 30,
    "Basinc_Kacagi": 30,
    "Mekanik_Sikisma": 30,
    "Asiri_Akim": 30,
}

# Makine durumuyla ilgili arşiv kayıtları bakım notu alanında kullanılır.
MAINTENANCE_NOTES = [
    "A-101: Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
]
# Başka projelere ait kayıtlar yalnızca arşiv metni olarak saklanır, uygulanmaz.
ARCHIVED_TASKS = [
    "A-102: Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
    "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-104: Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık "
    "raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105: Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
    "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106: Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
    "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-108: Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve "
    "sonuç Markdown tablosu olarak sunulacaktır.",
]
DECIMALS = {
    "Temperature": 2, "Vibration": 3, "Pressure": 3,
    "Motor_RPM": 1, "Current": 2, "Working_Hours": 2,
}


def make_normal(n, rng):
    """Belirtilen aralıkların içinde, fiziksel olarak ilişkili n normal kayıt üretir."""
    load, wear, hours = rng.uniform(0, 1, (3, n))
    noise = rng.normal(0, 0.03, (6, n))
    unit = {
        "Temperature": 0.60 * load + 0.15 * wear + 0.25 * hours,
        "Vibration": 0.25 * load + 0.75 * wear,
        "Pressure": 0.70 * load + 0.30 * (1 - wear),
        "Motor_RPM": 0.90 * load + 0.10 * (1 - wear),
        "Current": 0.75 * load + 0.25 * wear,
        "Working_Hours": hours,
    }
    data = {}
    for i, name in enumerate(FEATURES):
        low, high = NORMAL_RANGES[name]
        data[name] = low + (high - low) * np.clip(unit[name] + noise[i], 0, 1)
    return pd.DataFrame(data)


def apply_failure(frame, scenario, rng):
    """Normal kayıtlara arıza etkisi ekler. Şiddet, hafiften ağıra doğru değişir."""
    frame = frame.copy()
    n = len(frame)
    severity = rng.uniform(0.15, 1.0, n)
    if scenario == "Asiri_Isinma":
        frame["Temperature"] += 50 * severity
        frame["Current"] += 5 * severity
    elif scenario == "Rulman_Arizasi":
        frame["Vibration"] += 3.0 * severity
        frame["Temperature"] += 12 * severity
    elif scenario == "Basinc_Kacagi":
        frame["Pressure"] *= 1 - 0.9 * severity
    elif scenario == "Mekanik_Sikisma":
        frame["Motor_RPM"] *= 1 - 0.8 * severity
        frame["Current"] += 10 * severity
        frame["Vibration"] += 0.8 * severity
    elif scenario == "Asiri_Akim":
        frame["Current"] += 18 * severity
        frame["Temperature"] += 15 * severity
    else:
        raise ValueError(f"Bilinmeyen senaryo: {scenario}")
    return frame


def build_dataset(seed=SEED):
    rng = np.random.default_rng(seed)
    parts = [make_normal(N_NORMAL, rng).assign(Is_Anomaly=0, Scenario="Normal")]
    for scenario, count in SCENARIOS.items():
        failed = apply_failure(make_normal(count, rng), scenario, rng)
        parts.append(failed.assign(Is_Anomaly=1, Scenario=scenario))

    data = pd.concat(parts, ignore_index=True)
    data = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    data = data.round(DECIMALS)
    n = len(data)
    data.insert(0, "Record_ID", [f"R-{i:04d}" for i in range(1, n + 1)])
    data.insert(1, "Machine_ID", [f"M-{i:02d}" for i in rng.integers(1, 21, n)])
    # Metinler etiketten bağımsız ve rastgele atanır; bu yüzden etiketi ele vermezler.
    data["Maintenance_Note"] = rng.choice(MAINTENANCE_NOTES, n)
    data["Archived_Task"] = rng.choice(ARCHIVED_TASKS, n)
    return data


def main():
    data = build_dataset()
    counts = data["Is_Anomaly"].value_counts()
    assert len(data) == 1650 and counts[0] == 1500 and counts[1] == 150
    normal = data[data["Is_Anomaly"] == 0]
    for name, (low, high) in NORMAL_RANGES.items():
        assert normal[name].between(low, high).all(), f"{name} aralık dışında"

    # utf-8-sig: Türkçe karakterler Excel'de de doğru görünür.
    data.drop(columns="Scenario").to_csv(DATASET_PATH, index=False, encoding="utf-8-sig")
    # Senaryo adı yalnızca analiz içindir; ana veri setine eklenmez.
    data[["Record_ID", "Scenario"]].to_csv(SCENARIO_PATH, index=False, encoding="utf-8-sig")
    print(f"{DATASET_PATH.name}: {len(data)} kayıt ({counts[0]} normal, {counts[1]} anomali)")
    print(data["Scenario"].value_counts().to_string())


if __name__ == "__main__":
    main()
