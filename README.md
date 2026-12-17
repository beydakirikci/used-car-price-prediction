# İkinci El Araç Fiyatı Tahmini (Used Car Price Prediction)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/beydakirikci/used-car-price-prediction/blob/main/ikinci_el_arac_fiyat_tahmini.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline%20%7C%20GridSearchCV-orange)

Kaggle – **CarDekho Vehicle Dataset** (`Car details v3.csv`) kullanılarak ikinci el araçların satış fiyatını (`selling_price`, Hindistan Rupisi / INR) tahmin eden, veri sızıntısına (*data leakage*) karşı tamamen korumalı uçtan uca bir makine öğrenmesi regresyon projesi.

---

## Proje Akışı

1. **Veri Temizliği ve Bölme**
   - Ham veri seti: **8.128 satır, 13 sütun**.
   - Veri sızıntısını ve pahalı galeri ilanlarından kaynaklanan yanlılığı önlemek için eğitim/test ayrımından önce **1.202 tam tekrar eden satır (%14,79)** çıkarıldı → **6.926 tekil araç**.
   - Sabit `random_state=42` ile **%80 eğitim (5.540 araç)** / **%20 test (1.386 araç)** ayrımı yapıldı. Test seti yalnızca nihai değerlendirmede kullanıldı.

2. **Keşifçi Veri Analizi (EDA — Yalnızca Eğitim Seti)**
   - `selling_price` dağılımı güçlü biçimde sağa çarpık (`skewness = 5,48`; medyan `400.000 INR`, ortalama `521.486 INR`).
   - `year` ile pozitif ve 2012 sonrası doğrusal olmayan yükseliş (`r = +0,43`), `km_driven` ile negatif ilişki (`r = -0,18`).
   - `Automatic` vitesli araçların medyan fiyatı (`861.999 INR`), `Manual` araçların (`380.000 INR`) iki katından fazla ve çok daha geniş fiyat aralığına sahip.

3. **Özel Özellik Mühendisliği ve Sızıntısız Ön İşleme (`Pipeline`)**
   - **`VehicleFeatureEngineer` (Özel Scikit-Learn Dönüştürücüsü):**
     - `engine`, `max_power` ve `mileage` sütunlarından regex ile sayısal değerler çıkarıldı; geçersiz metinler (`"bhp"`) ve fiziksel olarak imkânsız sıfır değerler (`0`, `0.0 kmpl`) `NaN` yapıldı.
     - `mileage` sütunundaki iki farklı ölçü birimi (`kmpl` sıvı yakıtlar, `km/kg` CNG/LPG) sayısal değer (`mileage_val`) ve birim (`mileage_unit`) olarak ayrıldı.
     - Türetilen yeni özellikler: **`brand`** (`name` sütunundan marka çıkarımı), **`car_age`**, **`km_per_year`** ve **`power_per_cc`**.
   - **`ColumnTransformer`:**
     - Sayısal (9 sütun): `SimpleImputer(strategy="median")` + `StandardScaler()`
     - Kategorik (6 sütun): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
   - Tüm ön işleme adımları ve regresyon modeli tek bir **`Pipeline`** içinde birleştirilerek her çapraz doğrulama katmanında tüm istatistiklerin yalnızca ilgili katmanın eğitim verisinden öğrenilmesi sağlandı (**55 temiz sayısal özellik, 0 eksik değer**).

---

## Model Karşılaştırması (Aynı 5 Katlı Çapraz Doğrulama)

| Model | Eğitim RMSE (INR) | 5 Katlı CV Ortalama RMSE (INR) | CV Std RMSE (INR) | Değerlendirme |
|---|---:|---:|---:|---|
| **LinearRegression** | 258.737 | 273.029 | ± 39.596 | Eksik öğrenme (*underfitting*) |
| **DecisionTreeRegressor** | 14.536 | 231.532 | ± 32.551 | Aşırı öğrenme (*overfitting*) |
| **RandomForestRegressor** | 66.595 | **179.159** | **± 30.294** | En düşük hata & en yüksek kararlılık (5/5 katta 1.) |

---

## Hiperparametre Ayarı (`GridSearchCV`) ve Nihai Test Sonuçları

Seçilen `RandomForestRegressor` için aynı 5 katlı `KFold` üzerinde 24 kombinasyon (120 eğitim) tarandı:
- **En iyi kombinasyon:** `n_estimators=250`, `max_features=0.5`, `min_samples_leaf=1`, `max_depth=None`
- **CV RMSE İyileşmesi:** `179.159 INR` → **`173.964 INR`** (**5.195 INR / %2,90 azalma**)
- **En Önemli Özellikler:** `max_power_bhp` (%38), `power_per_cc` (%12), `year` (%11), `car_age` (%11), `engine_cc` (%7)

### Nihai Test Seti Performansı (1.386 Araç)

| Metrik | Değer |
|---|---:|
| **Test RMSE** | **133.155 INR** |
| **Test MAE** | **73.009 INR** (~%14,6 görece ortalama hata) |
| **Test R²** | **0,9192** (%91,9 açıklanan varyans) |

**Hata Analizi Özeti:**
- 600.000 INR altındaki 1.020 normal araçta MAE `42.263 – 63.802 INR` aralığında oldukça düşüktür.
- En büyük hatalar `> 2.000.000 INR` bandındaki az sayıdaki lüks araçta (ör. *BMW X7*, *Volvo S90*), eğitimde hiç geçmeyen nadir markalarda (*Lexus*) ve kritik motor gücü bilgisi eksik olan lüks araçlarda gözlenmiştir.

---

## Depo Yapısı

```text
used-car-price-prediction/
├── ikinci_el_arac_fiyat_tahmini.ipynb   # Uçtan uca analiz, görselleştirme ve modelleme notebook'u
├── Car details v3.csv                   # CarDekho ikinci el araç veri seti
├── requirements.txt                     # Gerekli Python kütüphaneleri
├── .gitignore
└── README.md
```

## Kurulum ve Çalıştırma

### Yerel Ortamda
```bash
git clone https://github.com/beydakirikci/used-car-price-prediction.git
cd used-car-price-prediction
pip install -r requirements.txt
jupyter notebook ikinci_el_arac_fiyat_tahmini.ipynb
```

### Google Colab'da
Sayfanın üstündeki **Open in Colab** butonuna tıklayarak notebook'u doğrudan açabilir ve `Car details v3.csv` dosyasını yükleyerek tüm hücreleri baştan sona çalıştırabilirsiniz.
