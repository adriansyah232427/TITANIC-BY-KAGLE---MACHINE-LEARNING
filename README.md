# Titanic Survival Prediction — Exploratory Data Analysis & Machine Learning Web Application

Aplikasi web berbasis Python dan Streamlit untuk menganalisis dataset manifest penumpang RMS Titanic serta memprediksi peluang keselamatan penumpang secara tunggal maupun massal (batch CSV). Proyek ini disusun sebagai tugas mata kuliah Machine Learning di Program Studi Teknik Informatika, Universitas Pamulang.

## Tim Pengembang

| No | Nama Mahasiswa | NIM | Institusi |
| :--- | :--- | :--- | :--- |
| 1 | Adriansyah Rivaldi | 241011401550 | Universitas Pamulang |
| 2 | Luis Figo Prabowo | 241011400860 | Universitas Pamulang |

## Latar Belakang & Tujuan

Peristiwa tenggelamnya kapal RMS Titanic pada 15 April 1912 menyimpan catatan historis penumpang yang banyak digunakan untuk mempelajari pemodelan klasifikasi biner. Aplikasi ini dibangun dengan tujuan:

1. Menyajikan eksplorasi struktur data, statistik deskriptif, dan profil kualitas dataset Titanic.
2. Menampilkan 10 visualisasi Exploratory Data Analysis (EDA) interaktif beserta interpretasi analitis.
3. Menerapkan data cleaning, feature engineering, encoding, dan scaling di dalam `Pipeline` Scikit-Learn untuk mencegah *data leakage*.
4. Melatih serta membandingkan empat algoritma klasifikasi: Decision Tree, Random Forest, Support Vector Machine (SVM), dan Gaussian Naive Bayes.
5. Mengevaluasi performa model secara menyeluruh menggunakan Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, dan Classification Report.
6. Menyediakan antarmuka prediksi tunggal dan prediksi massal berbasis unggah CSV yang dapat di-deploy secara online melalui Streamlit Community Cloud.

## Dataset

- **Sumber:** Kaggle — *Titanic: Machine Learning from Disaster* (`https://www.kaggle.com/competitions/titanic/data`)
- **File Utama:**
  - `data/train.csv` (891 baris x 12 kolom dengan target `Survived`: `0` = Tidak Selamat, `1` = Selamat)
  - `data/test.csv` (418 baris x 11 kolom untuk pengujian Batch Prediction)

## Metodologi

1. **Data Understanding:** Pemeriksaan dimensi data, tipe data, 5 data teratas, distribusi target, missing values, dan data duplikat.
2. **Exploratory Data Analysis (EDA):** Analisis 10 aspek utama termasuk distribusi target, pengaruh jenis kelamin, kelas tiket (`Pclass`), usia (`Age`), tarif (`Fare`), pelabuhan (`Embarked`), ukuran keluarga (`FamilySize`), korelasi antarvariabel, serta deteksi outlier.
3. **Preprocessing Pipeline:**
   - Menghapus duplikasi dan mengeluarkan `PassengerId` serta `Survived` dari matriks fitur `X`.
   - *Feature Engineering* (`TitanicFeatureEngineer`): `FamilySize`, `IsAlone`, `Title` (dari `Name`), `Deck` (dari `Cabin`), dan `FarePerPerson`.
   - Imputasi median (numerik) dan modus (kategorikal), `OneHotEncoder`, serta `StandardScaler` dipelajari hanya dari data training (80%).
4. **Pembagian Data:** `train_test_split` dengan rasio 80% training dan 20% testing (`random_state=42`, `stratify=y`).
5. **Pemodelan & Evaluasi:** Tuning 5-Fold Stratified Cross-Validation untuk Decision Tree, Random Forest, SVM, dan Gaussian Naive Bayes. Model terbaik dipilih secara objektif berdasarkan kombinasi F1-Score, ROC-AUC, Accuracy, dan Recall lalu disimpan ke `models/best_model.joblib`.

## Teknologi

- Python 3.10+
- Streamlit
- Pandas & NumPy
- Scikit-Learn & Joblib
- Plotly, Matplotlib & Seaborn
- Pillow

## Struktur Folder

```text
titanic-survival-prediction/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── logo.png
├── data/
│   ├── README_DATA.md
│   ├── train.csv
│   └── test.csv
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── prediction.py
├── app.py
├── download_data.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Cara Instalasi & Menjalankan Lokal

```bash
# 1. Masuk ke folder proyek
cd titanic-survival-prediction

# 2. Buat dan aktifkan virtual environment
python -m venv env
# Windows:
env\Scriptsctivate
# macOS / Linux:
source env/bin/activate

# 3. Install dependensi
pip install -r requirements.txt

# 4. Siapkan dataset train.csv & test.csv di folder data/
#    (atau jalankan skrip bantu berikut)
python download_data.py

# 5. Latih model dan simpan ke models/best_model.joblib
python -m src.train_model

# 6. Jalankan aplikasi Streamlit
streamlit run app.py
```

## Deployment ke Streamlit Community Cloud

1. Unggah seluruh isi folder proyek ke repository GitHub publik.
2. Masuk ke [share.streamlit.io](https://share.streamlit.io/) menggunakan akun GitHub.
3. Klik **Create app**, pilih repository, branch `main`, dan isi Main file path dengan `app.py`.
4. Klik **Deploy** dan tunggu proses instalasi dependensi selesai.

## Referensi

- Abu Tholib, M.Kom (2023). *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit* (Bab 3–Bab 7). Pustaka Nurja, Universitas Nurul Jadid.
- Kaggle Titanic Competition Dataset (`https://www.kaggle.com/competitions/titanic/data`).
