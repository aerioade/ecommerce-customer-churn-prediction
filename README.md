# Sistem Prediksi *E-Commerce Customer Churn* Berbasis Komparasi Algoritma Klasifikasi & *Explainable AI* (SHAP)

**Team-Based Project (TBP) Data Mining** — *End-to-End Machine Learning Pipeline* dan *Web Dashboard* Interaktif (**ChurnGuard**, berbasis **Next.js + FastAPI**) untuk memprediksi risiko berhentinya pelanggan (*customer churn*) pada platform *e-commerce*, dilengkapi interpretabilitas **SHAP (*SHapley Additive exPlanations*)** serta sistem **3-Tier Risk Stratification** untuk rekomendasi aksi retensi otomatis bagi tim CRM.

---

## Ringkasan Proyek

* **Jenis Tugas Data Mining:** Klasifikasi Biner (*Binary Classification* — `Churn` = `1` vs `Non-Churn` = `0`)
* **Dataset:** `data/raw/data_ecommerce_customer_churn.csv` (`3.941` baris mentah $\times$ `11` kolom: `10` fitur prediktor + `1` target `Churn`; **`3.269` baris unik** setelah standarisasi kategori dan deduplikasi)
* **3 Algoritma Pembanding (5-Fold Stratified CV, `RANDOM_STATE = 42`, `scoring='f1'`):**
  1. **Logistic Regression** (*Linear Baseline*) — Test F1 `58,43%`, ROC-AUC `0,9194`
  2. **Random Forest** (*Ensemble Bagging*) — Test F1 `78,11%`, ROC-AUC `0,9636`
  3. **XGBoost** (*Ensemble Boosting* — **Model Terbaik**) — Test F1 `80,17%`, ROC-AUC `0,9663`, Accuracy `92,97%`, Precision `74,40%`, Recall `86,92%`, Specificity `94,15%`
* **Explainable AI (XAI):** Penjelasan global & lokal berbasis **SHAP** (`TreeExplainer`) serta validasi ganda (*Global SHAP Importance* vs *XGBoost Gain Importance*).

---

## Protokol Metodologi & Aturan Teknis

1. **Skema Kolom Aktual (11 Kolom):** Menggunakan tepat 10 fitur prediktor (`Tenure`, `WarehouseToHome`, `NumberOfDeviceRegistered`, `PreferedOrderCat`, `SatisfactionScore`, `MaritalStatus`, `NumberOfAddress`, `Complain`, `DaySinceLastOrder`, `CashbackAmount`) dan 1 target (`Churn`).
2. **Protokol Anti-*Data Leakage*:**
   * Standarisasi kategori deterministik pada `PreferedOrderCat` (`'Mobile'` $\rightarrow$ `'Mobile Phone'`).
   * Penghapusan `672` baris duplikat setelah standarisasi kategori (`drop_duplicates()`) **sebelum** pemisahan data agar sampel identik tidak bocor ke *train* dan *test*.
   * *Stratified Train-Test Split* (`80:20`, `random_state=42`) dilakukan **sebelum** proses *fitting* `SimpleImputer`, `OneHotEncoder`, dan `StandardScaler` melalui `scikit-learn` `Pipeline` & `ColumnTransformer` (`2.615` baris latih : `654` baris uji).
3. **Tanpa SMOTE & Tanpa PCA:**
   * Penanganan *class imbalance* (rasio `5,13 : 1` pada data bersih) menggunakan pembobotan kelas internal (`class_weight='balanced'` untuk Logistic Regression & Random Forest; `scale_pos_weight = 5,1385` yang dihitung eksklusif dari `y_train` untuk XGBoost) agar distribusi data tetap alami.
   * Tanpa reduksi dimensi PCA untuk menjaga performa F1-Score serta mempertahankan nama fitur asli pada visualisasi SHAP.

---

## Sistem *3-Tier Risk Stratification*

Probabilitas *churn* $p = P(y = 1 \mid X)$ dipetakan menjadi tiga tingkat risiko bisnis melalui `src/risk_engine.py`:

| Tingkat Risiko | Ambang Probabilitas ($p$) | Rekomendasi Aksi Retensi Otomatis |
| :--- | :--- | :--- |
| **High Risk** | $p \ge 0.65$ | **Prioritas *Service Recovery*:** Hubungi pelanggan secara proaktif via tim CS/CRM dalam 24 jam, selesaikan komplain, dan berikan voucher retensi personal. |
| **Medium Risk** | $0.35 \le p < 0.65$ | **Kampanye *Re-Engagement*:** Kirim notifikasi personalisasi produk sesuai kategori favorit dan tawarkan promo *cashback* terarah. |
| **Low Risk** | $p < 0.35$ | ***Loyalty Reinforcement*:** Pertahankan loyalitas melalui program poin / VIP *tier* dan *early access* produk baru tanpa diskon agresif. |

---

## Struktur Repositori

```text
ecommerce-customer-churn-prediction/
├── data/
│   ├── raw/
│   │   └── data_ecommerce_customer_churn.csv
│   ├── processed/
│   │   ├── train_data.csv
│   │   └── test_data.csv
│   └── samples/                               # File contoh untuk uji Batch Prediction
│       ├── churnguard_sample_customers.csv    # 6 sampel (10 kolom fitur, mode INDEX)
│       ├── churnguard_sample_mixed_20.csv     # 20 sampel campuran 3 tier + CustomerID
│       └── churnguard_sample_edge_cases.csv   # 10 sampel missing value + 'Mobile' + CustomerID
├── src/
│   ├── __init__.py
│   ├── config.py                              # Konstanta global, path, skema 10 fitur, threshold risiko
│   ├── data_loader.py                         # Pembacaan CSV/Excel, validasi skema, standarisasi kategori
│   ├── eda.py                                 # Statistik deskriptif, duplikat, & deteksi outlier IQR
│   ├── preprocessing.py                       # ColumnTransformer & Pipeline anti-data leakage
│   ├── train.py                               # Training 3 model, 5-Fold CV, tuning, evaluasi, simpan artefak
│   ├── explainability.py                      # Komputasi SHAP global & lokal + validasi ganda
│   └── risk_engine.py                         # Logika 3-Tier Risk Stratification & rekomendasi retensi
├── models/                                    # Pipeline terlatih (.joblib) & shap_background.joblib
├── artifacts/                                 # Ringkasan EDA, metrik evaluasi, & feature importance (.json)
├── backend/
│   ├── __init__.py
│   └── main.py                                # REST API FastAPI penghubung model & artefak ML ke frontend
├── app/                                       # Halaman utama & styling Next.js App Router
├── components/                                # Komponen UI 5 tab (Overview, Individual, Batch, Analytics, EDA)
├── lib/                                       # Klien HTTP API & utilitas frontend
├── docs/
│   ├── md/                                    # Blueprint, context, dan rencana task proyek
│   └── latex/                                 # Naskah artikel jurnal LaTeX & gambar grafik
├── package.json                               # Konfigurasi & dependensi frontend Next.js
├── pnpm-lock.yaml                             # Lockfile versi dependensi frontend
├── requirements.txt                           # Daftar versi paket Python terkunci (==)
└── README.md
```

---

## Fitur *Web Dashboard* (Next.js + FastAPI)

1. **Overview (*Retention Command Center*):** Ringkasan distribusi *Risk Tier* seluruh data pelanggan bersih, faktor pendorong SHAP global teratas, serta daftar antrean prioritas retensi.
2. **Individual Prediction:** Form interaktif 10 fitur pelanggan, probabilitas *churn* (%), *Risk Tier Badge*, rekomendasi aksi retensi otomatis, serta kontribusi **SHAP lokal** (Top 3 pendorong & Top 3 penahan risiko).
3. **Batch Prediction (Unggah CSV / Excel):** Unduh template CSV 10 kolom, unggah berkas `.csv` atau `.xlsx` (mendukung kolom opsional `CustomerID` sebagai penanda identitas di tabel & hasil unduhan, serta otomatis mengimputasi sel kosong pada `Tenure`/`WarehouseToHome`/`DaySinceLastOrder` menggunakan median data latih yang tersimpan di pipeline), filter *Risk Tier*, dan unduh hasil prediksi CSV.
4. **Model Analytics:** Tabel komparasi metrik 3 model, grafik perbandingan F1-Score, kurva ROC-AUC gabungan, *Confusion Matrix* interaktif per model, dan validasi ganda *Global SHAP* vs *XGBoost Gain Importance*.
5. **EDA & Insights:** Statistik pembersihan data (`3.941` $\rightarrow$ `3.269` baris unik), distribusi label target, *churn rate* per kategori, tabel deteksi *outlier* IQR, dan ringkasan protokol anti-*data leakage*.

---

## Panduan Instalasi & Menjalankan Program

### Prasyarat
* **Python 3.13** (disarankan menggunakan *virtual environment* `.venv`)
* **Node.js** & **`pnpm`** (untuk menjalankan antarmuka Next.js)

### 1. Setup Environment Python (Sekali Saja)
Seluruh versi paket Python pada `requirements.txt` telah dikunci (`==`) agar kompatibel penuh dengan berkas model `.joblib` di repositori.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade -r requirements.txt
```

### 2. Setup Dependensi Frontend (Sekali Saja)
```powershell
pnpm install --frozen-lockfile
```

### 3. Menjalankan Aplikasi Web Dashboard (2 Terminal Terpisah)

* **Terminal 1 — Jalankan Backend API (FastAPI di port `8000`):**
  ```powershell
  # Pastikan .venv aktif terlebih dahulu
  uvicorn backend.main:app --reload --port 8000
  ```
  *(Alternatif di Windows tanpa aktivasi manual: `.\.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000`).*

* **Terminal 2 — Jalankan Frontend Web (Next.js di port `3000`):**
  ```powershell
  pnpm dev
  ```

Setelah kedua server berjalan, buka **`http://localhost:3000`** di browser (dan cek status API di `http://localhost:8000/api/health`).  
*(Jika API dijalankan di host/port lain, atur variabel lingkungan `NEXT_PUBLIC_API_BASE_URL` sebelum menjalankan frontend).*

### 4. (Opsional) Menjalankan Ulang Pipeline Training & SHAP dari Awal
Artefak model terlatih (`models/*.joblib`) dan evaluasi (`artifacts/*.json`) sudah tersedia di repositori. Jika ingin melatih ulang seluruh pipeline dari data mentah:
```powershell
python -m src.eda
python -m src.preprocessing
python -m src.train
python -m src.explainability
```

---

## Referensi Ilmiah Acuan (Scopus 2026)

1. **Inkesar, A. (2026).** *An Explainable Machine Learning Approach With Density-Regularized Oversampling for Industrial Customer Churn Prediction.* IEEE Access, Vol. 14, pp. 119355–119383.
2. **Hantash, L. A., et al. (2026).** *AI-Driven Customer Churn Prediction and Retention Intelligence from Behavioral Signals.* Journal of Intelligent Decision Making and Information Science (JIDMIS), Vol. 3(7s), pp. 1023–1041.
3. **Khan, M. I., et al. (2026).** *WPIS: Machine Learning-Driven E-Commerce Churn Prediction Integrating Technical Metrics and Information Quality for Strategic MIS Decision Support.* MDPI Information, Vol. 17(9), 886.
