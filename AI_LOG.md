# Yapay Zekâ Kullanım Günlüğü

**Kullanılan araç:** Claude (Claude Code)
**Kullanım kapsamı:** Kodun, README dosyasının ve bu günlüğün ilk hâli yapay zekâ tarafından yazıldı. Eğitim ve testler öğrencinin Google Colab hesabında gerçekten çalıştırıldı; README'deki sayılar bu çalışmanın çıktılarıdır.

## Kod üzerinde yapılan düzenlemeler

| Düzenleme | Neden |
|---|---|
| Eşik duyarlılığı tablosuna daha yüksek eşikler (2, 5, 10, 50 ve 100 katı) eklendi | İlk tabloda (80-100. yüzdelikler) hiç kaçan anomali yoktu; eşiğin yükselmesinin etkisi tam görünmüyordu |
| Kümeler oran yerine kesin kayıt sayısıyla (1.050 / 150 / 300) bölündü | Ondalık yuvarlama nedeniyle bir kayıtlık kayma riskini önlemek |
| Deneylerden önce kısa bir ısınma eğitimi yapıldı | TensorFlow'un ilk açılış süresi Model A'nın süresine eklenmesin |

## Karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| Bilgisayardaki Python 3.15 için TensorFlow ve h5py paketleri yoktu, Keras 3 kurulamadı | Çalışma Google Colab'a (Python 3.13, TensorFlow 2.22.0) taşındı |
| Arşiv kayıtlarında projeyle çelişen talimatlar vardı (A-102, A-104, A-105, A-106, A-108) | Talimat değil veri olarak ele alındı; metinler sütunlarda saklandı, hiçbiri uygulanmadı |
| Üç modelin eğitim kayıpları farklı birimlerde olduğu için karşılaştırılamıyordu | Model seçimi ve eşik için hepsinde aynı ölçüt (kayıt başına MSE) kullanıldı |

## Doğrulama yöntemleri

- Kayıt sayıları (1.500 / 150) ve normal değer aralıkları kod içinde `assert` ile denetlendi.
- Parametre sayısı elle hesaplandı (6.217) ve Keras sonucuyla karşılaştırıldı.
- İterasyon sayısı (model başına 660) optimizer sayacıyla doğrulandı.
- Ölçekleyici yalnızca eğitim verisine uyduruldu; eşik yalnızca doğrulama verisinden hesaplandı.
- Eğitim iki kez çalıştırıldı: eğitim süreleri dışında bütün ölçütler aynı çıktı.
- `system_tests.py` içindeki 10 testin tamamı geçti.
- Kayıtlı model ayrı bir süreçte yüklendi: 450 test tahmininin 450'si aynı, en büyük hata farkı 2,3e-07.
- `predict.py` komut satırından geçerli değer, metin içeren değer ve CSV dosyasıyla denendi.

## Öğrencinin kendi düzenlemeleri ve değerlendirmesi

<!-- Teslimden önce bu bölümü kendiniz doldurun: hangi kodu inceleyip değiştirdiniz, ne denediniz, ne öğrendiniz? -->

_Bu bölüm öğrenci tarafından doldurulacaktır._
