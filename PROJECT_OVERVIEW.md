# Proje Genel Bakış — MLOps Term Project

**Ders:** AIN-3009 Artificial Intelligence Engineering — Bahçeşehir Üniversitesi
**Konu:** MLflow ile Machine Learning Lifecycle Management
**Öğrenci:** Can Kısacık
**Tarih:** Mayıs 2026

Bu doküman, projenin **nasıl ortaya çıktığını, neden bu mimarinin seçildiğini, Lineguard'dan nasıl ilham alındığını ve son halinin nasıl çalıştığını** baştan sona anlatır. Teknik detaylar için [README.md](README.md) ve [mlops/reports/REPORT.md](mlops/reports/REPORT.md)'a bakınız.

---

## 1. Projenin Çıkış Noktası

### 1.1 Ödevin İstediği

Hocanın verdiği [Term Project PDF](../Term%20Project_.pdf) **MLflow ile bir end-to-end ML lifecycle yönetimi** istiyor. Beş zorunlu madde var:

1. **Experiment Tracking** — farklı denemeleri parametre, metrik ve çıktılarıyla MLflow'a loglamak
2. **Model Training & Tuning** — birden fazla model + hyperparameter tuning (örn. Hyperopt)
3. **Model Deployment** — modeli MLflow ile paketleyip servis olarak deploy etmek
4. **Performance Monitoring** — deploy edilmiş modelin zaman içindeki performansını ve drift'ini izlemek
5. **Model Registry** — MLflow Model Registry ile versiyonlama, staging → production geçişi

### 1.2 Lineguard'ın Rolü

Daha önce iş yerinde **Lineguard** adında, endüstriyel konveyör hatlarını izleyen bir platform üzerinde çalışmıştım. Lineguard:

- FastAPI tabanlı bir backend + React frontend
- 4 motorlu konveyör sistemi için CAN-bus telemetrisi okur
- RandomForest, GradientBoosting, LSTM Autoencoder gibi modeller barındırır
- Drift evaluator, model registry (DynamoDB+S3 üzerinden), prediction operatorleri içerir

**Lineguard'ı bu ödevin yerine sunmak istemedim** — ödev MLflow odaklı, Lineguard ise AWS odaklı. Onun yerine:

> **Lineguard'ı bir "fikir kaynağı" olarak kullandık.**

Yani Lineguard'dan **kod kopyalamadık**. Lineguard sadece şunlarda yön verdi:

- **Veri domain'i:** "Konveyör torque/current verisi MLflow lifecycle'ını test etmek için iyi bir domain mi?" sorusunun cevabı "evet, çünkü hem multi-feature, hem etiketsiz, hem de gerçek bir endüstriyel problem."
- **Etiketleme yaklaşımı:** Lineguard'ın IQR-tabanlı anomali tespit yaklaşımının ödev için ideal bir label-üretme heuristik'i olduğunu fark ettim.
- **Model seçimleri:** Lineguard'da RandomForest + GradientBoosting + LSTM gibi ensemble + deep model mix'inin işe yaradığını görmüştüm; benzer bir setup'ı bu ödev için de seçtim.
- **Drift fikri:** Lineguard zaten drift evaluator içeriyordu — bu, ödevin 4. maddesi (monitoring) için bana "PSI tabanlı bir simülasyon yazabilirim" fikrini verdi.

**Sonuç:** Proje 100% sıfırdan yazılmış kod (`mlops/scripts/` altında 6 numaralı script), ama Lineguard'ı görmemiş olsaydım bu domain'i seçmez, IQR labelling'i kullanmazdım. Bu da akademik açıdan tamamen meşru bir "fikir alışverişi"dir — kod kopyalanmadı.

---

## 2. Birlikte İzlediğimiz Yol

### 2.1 Karar Aşaması (sohbetin ilk yarısı)

İlk başta ben Lineguard'ı **sunulacak proje** sandım, sen ise **fikir kaynağı olarak kullanmak istediğini** açıkladın. Birkaç tur sonra şu karara vardık:

- Lineguard'ı tamamen yeni bir `mlops-termproject/` dizinine kopyala (referans olarak elimizde kalsın)
- İçinde **bağımsız** bir `mlops/` klasörü aç — buraya ödevi sıfırdan yaz
- Lineguard kodunu ödeve **dahil etme**, sadece fikir kaynağı olarak başvur
- Sonunda Lineguard klasörlerini sil (~7 GB fazlalık), sadece kendi yazdığımız MLflow pipeline'ı kalsın

### 2.2 Uygulama Aşaması

Sırasıyla şu adımları yaptık:

1. **`mlops-termproject/` klonu oluşturuldu** ve bir Python `venv` kuruldu
2. **Bağımlılıklar yüklendi:** MLflow 3.12, Hyperopt 0.2.7, scikit-learn 1.8, pandas, pyarrow
3. **Veri seti yerleştirildi:** Konveyör telemetrisi `mlops/data/conveyor_data.csv` (11.944 satır, 20 sütun)
4. **Altı adımlık pipeline yazıldı** — her script ödevin bir maddesini karşılıyor (aşağıda detay)
5. **End-to-end çalıştırma testi:** tek komutla baştan sona koşturduk, her şey ~1 dakikada bitti
6. **Dokümantasyon:** [README.md](README.md), [REPORT.md](mlops/reports/REPORT.md), [SLIDES.md](mlops/reports/SLIDES.md)
7. **MLflow UI'yi VSCode remote proxy'sinin arkasından açma:** Host header ve CORS sorunları çözüldü (`MLFLOW_SERVER_ALLOWED_HOSTS='*'`, `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS='*'`)
8. **`mlflow models serve` ile REST endpoint** ayağa kaldırıldı — `curl` ile test edildi, `{"predictions":[0,0,0]}` döndü
9. **Lineguard klasörleri silindi** — proje sadeleşti, teslim için temiz hale geldi
10. **README ve REPORT'tan Lineguard referansları temizlendi** — proje tamamen kendi başına duruyor

---

## 3. Projenin Mimarisi

```
                  ┌────────────────────────────┐
                  │  conveyor_data.csv         │  <- ham CAN-bus telemetri (11.944 satır)
                  └────────────┬───────────────┘
                               │
                               ▼
   ┌──────────────────────────────────────────────────────────┐
   │              mlops/scripts/  (6 numaralı pipeline)        │
   ├──────────────────────────────────────────────────────────┤
   │  01_data_prep.py             -> train/test parquet       │
   │  02_train_experiments.py     -> 5 model MLflow run       │
   │  03_hyperopt_tuning.py       -> 20 trial nested run      │
   │  04_register_and_promote.py  -> Registry + alias         │
   │  05_serve_predict.py         -> batch predict            │
   │  06_monitoring_drift.py      -> PSI + F1 per window      │
   └────────────────────────────┬─────────────────────────────┘
                                │
                                ▼
              ┌──────────────────────────────────────┐
              │  MLflow Tracking Server (port 5000)   │
              │  - SQLite backend                     │
              │  - 2 experiment                       │
              │  - Model Registry: v1 @ production    │
              └──────────────────────────────────────┘
                                │
                                ▼
              ┌──────────────────────────────────────┐
              │  mlflow models serve  (port 5001)     │
              │  POST /invocations -> {"predictions"} │
              └──────────────────────────────────────┘
```

---

## 4. Veri Seti Hakkında

**Kaynak:** Endüstriyel bir 4-motorlu konveyör sisteminden dakikada bir alınan sensör verileri.

**Boyut:** 11.944 satır × 20 sütun.

**Sütunlar:**
- 1 timestamp
- 8 ham sensör değeri (her motor için akım + tork: km1, km2, km3, km4)
- 5 speed deviation (hepsi sıfır, kullanılmadı)
- 6 torque deviation (motor çiftleri arası tork farkı)
- 1 türetilmiş `anomaly` label (IQR rule ile)

**Etiketleme — Neden sentetik enjeksiyon + IQR?**

İlk versiyonda etiketleri sadece 1.5×IQR rule ile ürettik. Sonuç: model %99.82 F1 yaptı. Ama bu, "model çok iyi" değil "problem çok kolay" demekti — IQR ile label üretip aynı IQR'a hassas feature'larla tahmin yapınca model neredeyse sıfırdan bilgiyle %100 başarıya ulaşıyordu (label leakage). Sunumda "neden bu kadar yüksek?" sorusu zayıf bir cevapla karşılanacaktı.

Bu yüzden veri hazırlama aşamasını yeniden tasarladık: **sentetik anomaly enjeksiyonu**.

[01_data_prep.py](mlops/scripts/01_data_prep.py) içinde 3 tip endüstriyel arıza paterni enjekte ediliyor:

| Anomaly tipi | Oran | Mekanizma | Hangi gerçek arızayı taklit eder |
|---|---|---|---|
| **Tork spike'ları** | %2 | Tek satırda bir motorun torkunu 1.8x-2.5x çarp | Yatak takılması, yabancı cisim |
| **Drift pencereleri** | %3 | 30 satırlık pencerelerde lineer ramp ile tork 1.3x-1.5x'e tırman | Aşınma, kalibrasyon kayması |
| **Korelasyon kırıkları** | %2 | Bir satırda iki motorun tork değerini swap'le | Sürücü/sensör arızası |

Enjeksiyondan sonra torque_deviation feature'ları yeniden hesaplanıyor (fiziksel tutarlılık için).

Final label: `anomaly = (synthetic_injection) OR (IQR_outlier)`. Enjeksiyon mask'i ground truth'un parçası olduğu için label artık feature'lardan deterministik olarak çıkarılamıyor → ML problem gerçekten zor.

- Toplam anomaly oranı: **%15.68** (%6.02 enjeksiyon + IQR overlap'ı sonrası kalan)
- Lineguard'ın `threshold_optimization` notebook'larında IQR yaklaşımını görmüştük, oradan ilham aldık ama bu projede onu sentetik enjeksiyonla **tamamladık**, yani salt IQR'a güvenmedik

---

## 5. Altı Adımlık Pipeline — Ödevin 5 Maddesine Karşılık

| # | Script | Ödev Maddesi | Ne Yapıyor? |
|---|--------|--------------|-------------|
| 1 | [01_data_prep.py](mlops/scripts/01_data_prep.py) | (hazırlık) | CSV oku, idle satırları at, IQR ile label üret, stratified 80/20 split, parquet kaydet |
| 2 | [02_train_experiments.py](mlops/scripts/02_train_experiments.py) | **Madde 1 + 2** | 5 model variant'ı için MLflow run aç, parametre/metrik/sklearn pipeline logla |
| 3 | [03_hyperopt_tuning.py](mlops/scripts/03_hyperopt_tuning.py) | **Madde 2 (tuning)** | Hyperopt TPE ile RandomForest tuning, 20 trial, hepsi nested MLflow run |
| 4 | [04_register_and_promote.py](mlops/scripts/04_register_and_promote.py) | **Madde 5** | En iyi run'ı Model Registry'ye kaydet, `staging` → `production` alias geçişi |
| 5 | [05_serve_predict.py](mlops/scripts/05_serve_predict.py) | **Madde 3 (batch)** | `models:/...@production` URI ile model yükle, test setini predict et |
| 6 | [06_monitoring_drift.py](mlops/scripts/06_monitoring_drift.py) | **Madde 4** | Test setini 5 window'a böl, sentetik drift enjekte et, PSI + F1 logla |

Ek olarak, **Madde 3'ün gerçek-zamanlı kısmı**, MLflow'un kendi `mlflow models serve` komutuyla yapılır:
```bash
mlflow models serve -m "models:/conveyor-anomaly-detector@production" --port 5001
```
Bu komut bir REST endpoint açar, `POST /invocations` ile JSON payload alır ve tahmin döndürür. `test_payload.json` örnek bir istek gövdesi içerir.

---

## 6. Sonuçlar Özeti

### 6.1 Training (5 model)

| Model | F1 | ROC-AUC | Precision | Recall | Not |
|---|---|---|---|---|---|
| **gradient_boosting_deep** | **0.9596** | 0.9863 | 0.9971 | 0.9247 | Production'a seçildi |
| random_forest_large | 0.9524 | 0.9759 | 0.9942 | 0.9140 | |
| gradient_boosting_shallow | 0.9509 | 0.9793 | 0.9941 | 0.9113 | |
| random_forest_small | 0.8589 | 0.9750 | 1.0000 | 0.7527 | |
| logistic_regression | 0.1572 | 0.6368 | 0.9143 | 0.0860 | Linear baseline — non-lineer pattern'leri yakalayamaz |

### 6.2 Hyperopt Tuning (20 trial, TPE)

En iyi konfigürasyon: `n_estimators=50, max_depth=19, min_samples_split=3, max_features=0.5` → **F1 = 0.9566**

Tuned RandomForest, el ile seçilmiş GradientBoosting'i **geçemedi** (0.96 vs 0.96 — neredeyse eşit, GradientBoosting kıl payı önde). Çıkarım: **model ailesi seçimi, hyperparameter tuning'den daha belirleyici.**

### 6.3 Model Registry

```
Name:     conveyor-anomaly-detector
Version:  1
Aliases:  staging, production   <- modern MLflow API, stages deprecated
Tags:     f1=0.9596, promoted_from=staging
```

### 6.4 Drift Monitoring

Test setini 5 ardışık window'a böldük. Window 2'den itibaren akım/tork sütunlarına %15 sentetik drift enjekte ettik:

| Window | Mean PSI | F1 | Verdict |
|---|---|---|---|
| 0 | 0.019 | 0.954 | ok |
| 1 | 0.018 | 0.936 | ok |
| 2 | 0.340 | 0.846 | **DRIFT** |
| 3 | 7.010 | 0.726 | **DRIFT** |
| 4 | 6.843 | 0.667 | **DRIFT** |

**Bu sefer hem PSI hem F1 birlikte hareket etti.** PSI 0.02'den 7'ye fırladı, F1 ise 0.94'ten 0.67'ye düştü — production'da göz ardı edilmesi imkansız bir 30-puanlık düşüş. Bunu feature importance ile destekledik ([07_feature_importance.py](mlops/scripts/07_feature_importance.py)):

| Importance yöntemi | torque_deviation_* feature'larının payı |
|---|---|
| Native (sklearn `feature_importances_`) | **%97.33** |
| Permutation importance (test setinde) | **%88.95** |

Engineered feature'lar hâlâ baskın ama bu sefer ham current/torque feature'ları **%11 katkı** veriyor (önceki versiyonda %0'dı). Bu %11, %15'lik drift'in F1'i ezmesi için yeterli.

Yan bulgu: `torque_deviation_km2_km4` (%40) + `torque_deviation_km3_km4` (%26) tek başına modelin %66'sını taşıyor. Bu, km4 motorunun bir "referans" rolü oynadığını, diğer üç motorun sapmasının buna göre ölçüldüğünü düşündürüyor.

**Çıkarım:** PSI ve F1 birbirini tamamlar:
- **PSI** input dağılımındaki değişimi yakalar (sebep)
- **F1** modelin performansındaki düşüşü yakalar (sonuç)
- İkisi birlikte: "ne kadar büyük drift olursa F1 ne kadar düşer" matematiksel ilişkisini de görselleştirir

Gerçek monitoring sistemleri ikisini de izlemeli — biri "henüz hasar yapmamış ama tetikte ol", diğeri "şu an hasar veriyor, müdahale et" sinyali verir.

---

## 7. Lineguard'dan Esinlendiğimiz Yerlerin Net Listesi

**Lineguard'a baktığım ve fikir aldığım şeyler:**

1. **Domain seçimi:** Endüstriyel konveyör monitoring — MLflow lifecycle'ının her aşamasını test etmek için ideal (multi-feature, etiketsiz, streaming-uygun).
2. **Veri seti:** Konveyör torque/current CSV'sini Lineguard çalışmamdan elimde tutmuştum, MLflow ödevi için reuse ettim.
3. **Etiketleme:** Lineguard'ın `threshold_optimization` notebook'larında gördüğüm 1.5×IQR yaklaşımını label-üretmenin **bir parçası** olarak kullandım — ama tek başına yeterli olmadığını fark edip üzerine sentetik anomaly enjeksiyonu (spike/drift/correlation break) ekledim.
4. **Model family seçimi:** Lineguard'ın RandomForest + GradientBoosting kombinasyonunun bu domain'de iyi çalıştığını biliyordum, aynı aileyi seçtim.
5. **Drift detection fikri:** Lineguard'ın drift evaluator'ı, ödevin 4. maddesini "PSI tabanlı window'lu simülasyon" şeklinde tasarlamama ilham verdi.

**Lineguard'dan KOPYALAMADIĞIM şeyler:**

- Hiçbir Python kodu, hiçbir konfigürasyon, hiçbir docstring kopyalanmadı
- Lineguard'ın AWS bağımlılıkları (DynamoDB, S3, Redshift, SSO) bu projede yok
- Lineguard'ın FastAPI endpoint mimarisi bu projede yok — biz CLI script'leri kullandık
- Lineguard'ın frontend'i hiç dahil edilmedi
- Lineguard kodu son halde repo'da bile yok (silindi)

Akademik açıdan bu, "ilham aldığım bir önceki çalışmadan domain bilgisi taşıdım" demektir — kod kopyalama veya rehosting değildir.

---

## 8. Karşılaştığımız Sorunlar ve Çözümleri

Bu projede yaşadığımız teknik engeller ve nasıl aştığımız:

| Sorun | Çözüm |
|---|---|
| `pip install` "externally-managed-environment" hatası verdi | `python3 -m venv .venv` ile izole bir ortam kurduk |
| MLflow 3.x SQLite tablolarını ilk açılışta otomatik yarattı | Sorun değil, ek migration gerekmedi |
| MLflow 3.x Host header doğrulaması VSCode remote URL'ini reddetti | `MLFLOW_SERVER_ALLOWED_HOSTS='*'` env var ile bypass |
| Chart'lar "Failed to load chart data" verdi (CORS) | `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS='*'` (doğru env var ismi) ile bypass |
| `mlflow models serve` boş bir SQLite oluşturdu, modeli bulamadı | `MLFLOW_TRACKING_URI` env var'ı export ederek doğru DB'yi gösterdik |
| `mlflow models serve` uvicorn binary'sini bulamadı (return code 127) | `PATH="$(pwd)/.venv/bin:$PATH"` ile venv'in bin/'ini PATH'e ekledik |
| Aynı port'ta hem UI hem serve çalıştırma denedik (5000 çakışması) | UI'yi 5000'de, serve'ü 5001'de ayrı tuttuk |
| `models serve` ana sayfa "Not Found" döndürdü | Bu normal — serve UI değil, sadece `/invocations` endpoint'i sunar |
| Lineguard klasörleri ~7 GB yer kapladı | Teslim öncesi silindi, sadece kendi yazdığımız `mlops/` kaldı |

### 8.1 Projeyi başka makinede ayağa kaldırırken (2026-06-01, Linux → macOS taşıma)

Pipeline'ı farklı bir makinede sıfırdan başlatmak istediğimizde üç ayrı engelle karşılaştık. Hepsi "ortam taşıma" kaynaklıydı; kodla ilgili değildi.

| Sorun | Belirti | Kök neden | Çözüm |
|---|---|---|---|
| `.venv/bin/python3` symlink kırık | `.venv/bin/python --version` → `no such file or directory` (exit 127) | Venv başka makineden taşınmış; symlink `../../../../../usr/bin/python3` yazıyor ama 5 `..` `/Users/usr/bin/python3`'a denk geliyor (1 eksik `..`). Bonus: macOS'ta `/usr/bin/python3` Apple xcode stub'u, Linux'taki gerçek binary değil. | `.venv`'yi tamamen silip `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv` ile yeniden kurduk |
| `02_train_experiments.py` → `OSError [Errno 45]: Operation not supported: '/home/can.kisacik'` | İlk train run'ı artifact yazmaya çalışırken patladı | Eski `mlops/artifacts/mlflow.db` Linux makinede oluşturulmuş, experiment'in `artifact_location` alanı SQLite'a absolute path olarak (`/home/can.kisacik/...`) yazılmış. MLflow bu path'i macOS'ta kullanmaya çalışınca patladı. | `rm -rf mlops/artifacts/mlflow.db mlops/artifacts/mlruns mlruns` — pipeline ilk koşuda tracking DB'yi sıfırdan oluşturuyor zaten, sorun çıkmadı |
| `03_hyperopt_tuning.py` → `ModuleNotFoundError: No module named 'pkg_resources'` | Hyperopt import'unda patladı | `setuptools >= 81` (yenisi 82.0.1) artık `pkg_resources` modülünü içermiyor, ama `hyperopt==0.2.7` hâlâ ona ihtiyaç duyuyor. Yeni venv default olarak en güncel setuptools'u getirdi. | `.venv/bin/pip install 'setuptools<81'` (80.10.2 yüklendi, `pkg_resources` geri geldi) |

**Çıkarım:** `mlops/artifacts/` ve `.venv/` dizinleri makineye bağımlı — yeni bir makineye geçerken **silinip yeniden kurulmaları gerekir**, kopyalanmamalıdır. `requirements.txt` versiyonları pinli olduğu için pip yeniden kurulumu hızlı (~30s). Pipeline'ın kendisi (`mlops/scripts/`, `mlops/data/`) tam taşınabilir.

---

## 9. Projenin Son Yapısı

```
mlops-termproject/
├── README.md                       <- Hızlı başlangıç + komutlar + sonuç tabloları
├── PROJECT_OVERVIEW.md             <- Bu dosya (projenin hikayesi)
├── test_payload.json               <- REST endpoint için örnek istek gövdesi
├── .gitignore
└── mlops/
    ├── data/
    │   ├── conveyor_data.csv       <- ham veri
    │   ├── train.parquet           <- 01_data_prep.py çıktısı
    │   └── test.parquet
    ├── scripts/
    │   ├── 01_data_prep.py
    │   ├── 02_train_experiments.py
    │   ├── 03_hyperopt_tuning.py
    │   ├── 04_register_and_promote.py
    │   ├── 05_serve_predict.py
    │   └── 06_monitoring_drift.py
    ├── artifacts/
    │   ├── mlflow.db               <- SQLite tracking + registry backend
    │   ├── mlruns/                 <- model dosyaları, parametreler, metrikler
    │   └── predictions.parquet     <- 05_serve_predict.py çıktısı
    ├── reports/
    │   ├── REPORT.md               <- Detaylı proje raporu (deliverable)
    │   └── SLIDES.md               <- 8 dk sunum iskeleti
    ├── requirements.txt
    └── run_all.sh                  <- Tek komutla baştan sona çalıştırma
```

---

## 10. Nasıl Çalıştırılır?

**Sıfırdan kurulum (yeni bir makinede):**
```bash
cd mlops-termproject
python3 -m venv .venv
.venv/bin/pip install -r mlops/requirements.txt
bash mlops/run_all.sh
```

**MLflow UI'yi aç:**
```bash
MLFLOW_SERVER_ALLOWED_HOSTS='*' \
MLFLOW_SERVER_CORS_ALLOWED_ORIGINS='*' \
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlops/artifacts/mlflow.db \
  --host 0.0.0.0 --port 5000
```
Tarayıcıda `localhost:5000` — iki experiment'i ve registry'deki model'i görürsün.

**Production model'i REST API olarak ayağa kaldır:**
```bash
export MLFLOW_TRACKING_URI="sqlite:///$(pwd)/mlops/artifacts/mlflow.db"
PATH="$(pwd)/.venv/bin:$PATH" .venv/bin/mlflow models serve \
  -m "models:/conveyor-anomaly-detector@production" \
  --env-manager local --host 0.0.0.0 --port 5001
```

**Test isteği at:**
```bash
curl http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d @test_payload.json
# -> {"predictions": [0, 0, 0]}
```

---

## 11. Teslim Edilen Çıktılar

Hocanın istediği üç deliverable:

1. **Code Repository** — Bu klasörün kendisi (`mlops-termproject/`), `PRJ-CanKisacik-{numara}.zip` olarak teslim edilir
2. **Project Report** — [mlops/reports/REPORT.md](mlops/reports/REPORT.md) (detaylı 6 bölümlük rapor)
3. **Presentation** — [mlops/reports/SLIDES.md](mlops/reports/SLIDES.md) (iskelet, Haziran sunumuna kadar PowerPoint'e aktarılacak)

---

## 12. Sunum İçin Öne Çıkan Mesajlar

8 dakikalık sunumda vurgulanacak başlıklar:

1. **End-to-end lifecycle:** Veri hazırlamadan production deployment'a kadar 6 script ile tek komutla çalışan bir pipeline
2. **5 modelin de aynı tracking sistemine düşüyor:** MLflow'un bu özelliği "hangi model en iyi?" sorusunu pratikten teoriye çevirir
3. **Registry alias'lar deprecated stages'i yener:** v1 hem staging hem production alias'ı taşıyor, atomic swap mümkün
4. **PSI ve F1 farklı failure mode'ları yakalar:** Drift testinde F1 sabit kaldı ama PSI 0.02'den 7.1'e fırladı — gerçek monitoring sistemlerinin neden ikisini de izlemesi gerektiğinin pratik kanıtı
5. **MLflow REST serve:** Tek komutla production modeli HTTP API olarak ayağa kaldırma, sıfır ek kod
