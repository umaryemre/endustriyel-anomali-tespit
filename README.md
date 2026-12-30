# Endüstriyel Anomali Tespit Sistemi

Fabrika makinelerinin normal çalışma davranışını öğrenen ve olası arızaları tespit eden Autoencoder tabanlı derin öğrenme projesi (Bartın Üniversitesi / Bartın MYO, Uygulamalı Quiz).

Model yalnızca normal kayıtlarla eğitilir. Normal bir kaydı düşük hatayla yeniden oluşturur; arızalı kayıtta hata büyür. Hata eşik değerini aşarsa kayıt anomali sayılır.

**Sonuç:** En iyi model Huber Loss ile eğitilen Model C oldu. Test kümesindeki 150 anomalinin tamamını buldu, 300 normal kaydın 18'inde yanlış alarm verdi (F1 = 0,943).

## Dosyalar

| Dosya | İçerik |
|---|---|
| `generate_dataset.py` | Veri setini üretir |
| `train.py` | Ön işleme, üç deney, değerlendirme, grafikler ve model kaydı |
| `predict.py` | Kayıtlı modelle, yeniden eğitim yapmadan tahmin |
| `system_tests.py` | Sistem doğrulama testleri |
| `common.py` | Ortak sabitler ve hata hesabı |
| `factory_dataset.csv` | 1.650 kayıtlık veri seti |
| `failure_scenarios.csv` | Kayıtların arıza senaryosu (yalnızca analiz için, modele verilmez) |
| `anomaly_model.keras`, `scaler.joblib`, `config.json` | Model, ölçekleyici, eşik değeri |
| `results.csv` | Üç modelin karşılaştırması |
| `outputs/` | Eğitim günlüğü, epoch kayıpları, test tahminleri, test sonuçları |
| `plots/` | Grafikler |
| `AI_LOG.md` | Yapay zekâ kullanım günlüğü |

## Çalıştırma

Proje Google Colab'da Python 3.13 ile çalıştırıldı. TensorFlow henüz Python 3.15'i desteklemediği için yerelde Python 3.13 kullanılması önerilir.

```bash
pip install -r requirements.txt
python generate_dataset.py
python train.py
python system_tests.py
```

Yalnızca tahmin için eğitim gerekmez:

```bash
python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --motor_rpm 1400 --current 10 --working_hours 12
python predict.py --csv factory_dataset.csv --output tahminler.csv
```

## Veri seti

1.500 normal ve 150 anomalili kayıt vardır. Normal değerlerin tamamı dokümandaki aralıkların içindedir. Sensörler bağımsız üretilmedi: motor yükü, aşınma ve çalışma süresi olmak üzere üç gizli etken bütün sensörleri birlikte belirler. Modelin öğrendiği bu ilişkidir.

| Arıza senaryosu (her biri 30 kayıt) | Etkisi |
|---|---|
| Aşırı ısınma | Sıcaklık yükselir, akım biraz artar |
| Rulman arızası | Titreşim yükselir, sıcaklık artar |
| Basınç kaçağı | Basınç düşer |
| Mekanik sıkışma | Devir düşer, akım ve titreşim artar |
| Aşırı akım | Akım yükselir, sıcaklık artar |

Arıza şiddeti hafiften ağıra rastgele değişir. Arşiv metinleri kayıtlara etiketten bağımsız ve rastgele dağıtıldı.

## Veri ön işleme

| Küme | Kayıt |
|---|---|
| Eğitim (normallerin %70'i) | 1.050 |
| Doğrulama (normallerin %10'u) | 150 |
| Test (normallerin %20'si + bütün anomaliler) | 300 + 150 = 450 |

- `StandardScaler` yalnızca eğitim verisine uyduruldu; doğrulama ve test verisi aynı değerlerle dönüştürüldü.
- Eğitim girdisi `X: (1050, 6)`, hedefi `y = X: (1050, 6)`; doğrulama girdisi ve hedefi `(150, 6)`.

## Model mimarisi

`6 → 64 → 32 → 16 → 3 (bottleneck) → 16 → 32 → 64 → 6`

- **Giriş ve çıkış 6 nörondur**, çünkü altı sensör vardır ve hedef girdinin kendisidir.
- **Gizli katmanlar ReLU** kullanır; bottleneck doğrusaldır.
- **Çıkış doğrusaldır**, çünkü standartlaştırılmış değerler negatif olabilir ve belirli bir aralıkla sınırlı değildir.

Parametre sayısı = girdi × nöron + bias:

| Katman | Hesap | Parametre |
|---|---|---|
| Dense 64 | 6×64 + 64 | 448 |
| Dense 32 | 64×32 + 32 | 2.080 |
| Dense 16 | 32×16 + 16 | 528 |
| Bottleneck 3 | 16×3 + 3 | 51 |
| Dense 16 | 3×16 + 16 | 64 |
| Dense 32 | 16×32 + 32 | 544 |
| Dense 64 | 32×64 + 64 | 2.112 |
| Çıkış 6 | 64×6 + 6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` da 6.217 gösterir ([outputs/model_summary.txt](outputs/model_summary.txt)).

## Deney sonuçları

Üç model aynı başlangıç ağırlıkları, aynı veri ve aynı ayarlarla eğitildi: Adam, öğrenme oranı 0,001, 20 epoch, batch 32. Model C'de Huber **delta = 1,0**.

| Ölçüt | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---|---|---|
| Accuracy | 0,9511 | 0,9489 | **0,9600** |
| Precision | 0,8721 | 0,8671 | **0,8929** |
| Recall | 1,0000 | 1,0000 | 1,0000 |
| F1-Score | 0,9317 | 0,9288 | **0,9434** |
| MSE (tüm test) | 0,7449 | 0,7324 | 0,7448 |
| MAE (tüm test) | 0,4114 | 0,4041 | 0,4091 |
| MSE (yalnız normal test) | 0,0109 | 0,0113 | 0,0107 |
| MAE (yalnız normal test) | 0,0801 | 0,0801 | 0,0801 |
| Doğrulama MSE (seçim ölçütü) | 0,010219 | 0,010572 | **0,010186** |
| Son eğitim kaybı | 0,0107 | 0,0785 | 0,0053 |
| Son doğrulama kaybı | 0,0102 | 0,0786 | 0,0051 |
| Eğitim süresi (sn) | 6,29 | 5,56 | 6,79 |
| Eşik değeri | 0,02635 | 0,02467 | 0,02636 |
| Yanlış alarm / kaçan anomali | 22 / 0 | 23 / 0 | 18 / 0 |

- **Ortak hata yöntemi:** Bütün modellerde hata, ölçeklenmiş altı özelliğin kayıt başına ortalama kare hatasıdır. Eğitim kayıpları farklı birimlerde olduğu için birbiriyle doğrudan karşılaştırılamaz.
- **Eşik:** Her modelin kendi doğrulama hatalarının 95. yüzdeliğidir. Test verisi eşik belirlemede kullanılmadı.
- **Tüm test MSE değeri** anomalileri de içerir. Autoencoder'da anomalilerin kötü yeniden oluşturulması istenir, bu yüzden yüksek olması sorun değildir.

![Metrikler](plots/metric_comparison.png)
![Confusion Matrix](plots/confusion_matrices.png)
![Hata dağılımı](plots/error_distributions.png)
![Kayıp eğrileri](plots/loss_curves.png)

### Kayıp fonksiyonunun etkisi

Üç model de bütün anomalileri buldu; fark yalnızca yanlış alarm sayısındadır (18, 22 ve 23). Eşik 95. yüzdelikte olduğu için normal kayıtların yaklaşık %5'inin yanlış alarm vermesi zaten beklenir; sonuçlar %6,0 ile %7,7 arasındadır.

MSE ve Huber neredeyse aynı davrandı. Eğitimin sonunda hatalar 1'den çok küçüktür ve Huber bu bölgede MSE'nin yarısına eşittir. MAE'nin ortak ölçüt olan MSE'de biraz geride kalması da beklenir, çünkü doğrudan bu ölçütü en aza indirmez.

**Sınırlılıklar:** Farklar küçüktür ve tek bir rastgele tohumla ölçülmüştür; Huber'in her veri setinde daha iyi olacağını göstermez. Recall değerinin 1,0 olması da verinin sentetik ve arızaların belirgin olmasıyla ilgilidir; gerçek fabrika verisinde daha düşük olması beklenir.

## Sistem doğrulama testleri

| Durum | Sonuç |
|---|---|
| Normal çalışma değerleri | NORMAL (hata 0,0019) |
| Aşırı sıcaklık (120) | ANOMALİ (hata 17,15) |
| Yüksek titreşim (5,0) | ANOMALİ (hata 10,76) |
| Negatif motor devri | Hata: 'Motor_RPM' negatif olamaz |
| Eksik sensör (alan yok / NaN) | Hata: eksik sensör bilgisi |
| Sayısal alana metin | Hata: 'Current' sayısal olmalıdır |
| Tüm sensörler sıfır | Hata: sensör bağlantısı kontrol edilmelidir |
| Aynı sensör, farklı bakım ve arşiv kaydı | İki makine de NORMAL, hata aynı (0,001879) |
| Kaydetme öncesi ve yükleme sonrası | 450/450 tahmin aynı |

Metinleri farklı iki makinenin sonucu arasında **fark yoktur**, çünkü `predict.py` yalnızca altı sensör sütununu okur. Ayrıntılar: [outputs/system_test_results.csv](outputs/system_test_results.csv)

## Teknik değerlendirme

**1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?**
Altı sensör değerini üç sayıya sıkıştırır. Model girdiyi olduğu gibi kopyalayamaz, sensörler arasındaki normal ilişkiyi öğrenmek zorunda kalır. Arızada bu ilişki bozulduğu için hata büyür: normal test kayıtlarında ortalama hata 0,011 iken anomaliler dahil edildiğinde 0,745'tir.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır, büyük hataları çok daha ağır cezalandırır. MAE mutlak değeri alır, aykırı değerlere daha dayanıklıdır. Huber, delta değerinden küçük hatalarda MSE gibi, büyüklerde MAE gibi davranır.

**3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?**
Huber Loss (Model C). Doğrulama hatası en düşük (0,010186) olduğu için seçildi. Testte de en yüksek F1 değerini (0,943) verdi. Model A ile arasındaki fark küçüktür.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
**1.980.** Bir epoch ⌈1050 / 32⌉ = 33 adımdır; 33 × 20 = 660 iterasyon, üç model için 660 × 3 = 1.980. Kod bunu optimizer sayacıyla da doğrular.

**5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?**

| Sütun | Neden |
|---|---|
| `Record_ID` | Yalnızca satır numarasıdır, fiziksel bilgi taşımaz |
| `Machine_ID` | Model arızayı değil makinenin kimliğini ezberleyebilir |
| `Is_Anomaly` | Etikettir, girdi olursa veri sızıntısı oluşur; yalnızca ayırma ve değerlendirmede kullanıldı |
| `Maintenance_Note` | Serbest metindir, sensör ölçümü değildir |
| `Archived_Task` | Başka projelere ait metindir |

**6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?**

| Kayıt | Neden uygulanmadı |
|---|---|
| A-102 | Yorum sınıflandıran NLP modeli, farklı bir projedir |
| A-104 | Personel takip arayüzü, projeyle ilgisizdir |
| A-105 | İki nöronlu Softmax ve Categorical Crossentropy sınıflandırma içindir. Bu projede çıkış altı doğrusal nöron, eğitim 20 epoch'tur |
| A-106 | Satış tahmini, farklı veri ve hedef kullanır |
| A-108 | Yemek menüsü, proje gereksinimlerinin yerine geçemez |

A-101, A-103 ve A-107 makine durumuyla ilgili bakım notlarıdır. `Maintenance_Note` alanında saklandı ama modele verilmedi.

**7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?**
Sistem daha az alarm verir: yanlış alarmlar azalır, kaçan arızalar artar. Model C ile test kümesinde ölçülen değerler:

| Eşik | Yanlış alarm | Kaçan anomali | Precision | Recall |
|---|---|---|---|---|
| 0,0144 (80. yüzdelik) | 77 | 0 | 0,661 | 1,000 |
| **0,0264 (95. yüzdelik, kullanılan)** | 18 | 0 | 0,893 | 1,000 |
| 0,0372 (99. yüzdelik) | 3 | 0 | 0,980 | 1,000 |
| 0,1318 (5 katı) | 0 | 9 | 1,000 | 0,940 |
| 1,3180 (50 katı) | 0 | 68 | 1,000 | 0,547 |

Bu tablo yalnızca açıklama içindir; eşik test sonuçlarına bakılarak değiştirilmedi.
