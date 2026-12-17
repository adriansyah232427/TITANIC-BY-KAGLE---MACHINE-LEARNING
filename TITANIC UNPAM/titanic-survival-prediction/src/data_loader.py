"""
src/data_loader.py
Modul untuk memuat dataset Titanic dan menghasilkan ringkasan Data Understanding.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import urllib.request
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_TRAIN_PATH = DATA_DIR / "train.csv"
DEFAULT_TEST_PATH = DATA_DIR / "test.csv"

PUBLIC_TRAIN_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

ATTRIBUTE_DICTIONARY = pd.DataFrame([
    {
        "Kolom": "PassengerId",
        "Tipe": "Numerik (ID)",
        "Deskripsi": "Nomor identitas unik setiap penumpang.",
        "Peran Model": "Dieliminasi (Bukan Fitur)",
        "Hubungan dengan Keselamatan": "Tidak memiliki makna prediktif; jika dimasukkan dapat memicu overfitting.",
    },
    {
        "Kolom": "Survived",
        "Tipe": "Kategorikal Biner (Target)",
        "Deskripsi": "Status keselamatan: 0 = Tidak Selamat, 1 = Selamat.",
        "Peran Model": "Target (y)",
        "Hubungan dengan Keselamatan": "Variabel dependen yang menjadi sasaran prediksi model klasifikasi.",
    },
    {
        "Kolom": "Pclass",
        "Tipe": "Kategorikal Ordinal",
        "Deskripsi": "Kelas tiket penumpang: 1 = Kelas 1 (Atas), 2 = Kelas 2 (Menengah), 3 = Kelas 3 (Bawah).",
        "Peran Model": "Fitur Prediktor",
        "Hubungan dengan Keselamatan": "Mencerminkan status sosial-ekonomi serta jarak akses kabin ke sekoci.",
    },
    {
        "Kolom": "Name",
        "Tipe": "Teks",
        "Deskripsi": "Nama lengkap penumpang termasuk gelar sosial (Mr, Mrs, Miss, Master, dll.).",
        "Peran Model": "Basis Feature Engineering (Title)",
        "Hubungan dengan Keselamatan": "Gelar sosial memberi sinyal gender, kelompok usia, status pernikahan, dan status sosial.",
    },
    {
        "Kolom": "Sex",
        "Tipe": "Kategorikal Nominal",
        "Deskripsi": "Jenis kelamin penumpang (male / female).",
        "Peran Model": "Fitur Prediktor",
        "Hubungan dengan Keselamatan": "Berhubungan sangat kuat karena protokol evakuasi memprioritaskan perempuan dan anak-anak.",
    },
    {
        "Kolom": "Age",
        "Tipe": "Numerik Kontinu",
        "Deskripsi": "Usia penumpang dalam tahun (pecahan untuk bayi < 1 tahun).",
        "Peran Model": "Fitur Prediktor",
        "Hubungan dengan Keselamatan": "Anak-anak lebih diprioritaskan saat evakuasi dibanding kelompok usia dewasa/lansia.",
    },
    {
        "Kolom": "SibSp",
        "Tipe": "Numerik Diskrit",
        "Deskripsi": "Jumlah saudara kandung dan/atau pasangan yang turut berlayar.",
        "Peran Model": "Fitur & Basis FamilySize",
        "Hubungan dengan Keselamatan": "Memengaruhi dinamika saling bantu menuju sekoci; keluarga besar lebih sulit terkoordinasi.",
    },
    {
        "Kolom": "Parch",
        "Tipe": "Numerik Diskrit",
        "Deskripsi": "Jumlah orang tua dan/atau anak yang turut berlayar.",
        "Peran Model": "Fitur & Basis FamilySize",
        "Hubungan dengan Keselamatan": "Mengindikasikan keberadaan tanggungan keluarga saat evakuasi berlangsung.",
    },
    {
        "Kolom": "Ticket",
        "Tipe": "Teks Alfanumerik",
        "Deskripsi": "Kode/nomor tiket penumpang dengan format beragam.",
        "Peran Model": "Dieliminasi",
        "Hubungan dengan Keselamatan": "Kardinalitas tinggi dan tidak terstruktur; tidak dipakai langsung untuk menghindari noise.",
    },
    {
        "Kolom": "Fare",
        "Tipe": "Numerik Kontinu",
        "Deskripsi": "Tarif tiket penumpang dalam satuan Pound Sterling.",
        "Peran Model": "Fitur & Basis FarePerPerson",
        "Hubungan dengan Keselamatan": "Berkorelasi dengan kelas tiket dan akses fasilitas dek atas dekat sekoci.",
    },
    {
        "Kolom": "Cabin",
        "Tipe": "Teks Alfanumerik",
        "Deskripsi": "Nomor kabin penumpang (huruf pertama menandakan dek kapal).",
        "Peran Model": "Basis Feature Engineering (Deck)",
        "Hubungan dengan Keselamatan": "Lokasi dek serta ketersediaan catatan kabin berasosiasi dengan kelas tiket.",
    },
    {
        "Kolom": "Embarked",
        "Tipe": "Kategorikal Nominal",
        "Deskripsi": "Pelabuhan keberangkatan: C = Cherbourg, Q = Queenstown, S = Southampton.",
        "Peran Model": "Fitur Prediktor",
        "Hubungan dengan Keselamatan": "Mencerminkan komposisi demografis dan kelas penumpang dari tiap pelabuhan.",
    },
])


def fetch_public_titanic_csv(save_path: Optional[Path] = None) -> pd.DataFrame:
    """Mengunduh train.csv dari mirror publik GitHub (identik dengan Kaggle train.csv)."""
    target_path = Path(save_path) if save_path is not None else DEFAULT_TRAIN_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(PUBLIC_TRAIN_URL, target_path)
    return pd.read_csv(target_path)


def load_titanic_data(
    filepath: Optional[Path] = None,
    auto_download: bool = False,
) -> pd.DataFrame:
    """
    Memuat dataset Titanic dari file CSV lokal.
    Jika auto_download=True dan file tidak ditemukan, mencoba mengunduh dari mirror publik.
    """
    target_path = Path(filepath) if filepath is not None else DEFAULT_TRAIN_PATH
    if not target_path.exists():
        if auto_download:
            return fetch_public_titanic_csv(target_path)
        raise FileNotFoundError(
            f"File dataset tidak ditemukan di: {target_path}. "
            "Unduh train.csv dari Kaggle dan simpan di folder 'data/', "
            "atau jalankan 'python download_data.py'."
        )
    return pd.read_csv(target_path)


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Menghasilkan ringkasan lengkap Data Understanding dari DataFrame Titanic."""
    n_rows, n_cols = df.shape
    n_duplicates = int(df.duplicated().sum())

    missing_count = df.isnull().sum()
    missing_pct = (missing_count / n_rows * 100).round(2) if n_rows > 0 else 0.0

    column_info = pd.DataFrame({
        "Nama Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Non-Null Count": df.notnull().sum().values,
        "Missing Values": missing_count.values,
        "Missing (%)": missing_pct.values,
        "Nilai Unik": df.nunique().values,
    })

    missing_df = (
        column_info[column_info["Missing Values"] > 0]
        .sort_values(by="Missing (%)", ascending=False)
        .reset_index(drop=True)
    )

    target_summary = None
    survived_count = None
    not_survived_count = None
    survival_rate = None

    if "Survived" in df.columns:
        counts = df["Survived"].value_counts().sort_index()
        not_survived_count = int(counts.get(0, 0))
        survived_count = int(counts.get(1, 0))
        survival_rate = round((survived_count / n_rows) * 100, 2) if n_rows > 0 else 0.0

        target_summary = pd.DataFrame({
            "Kelas": [0, 1],
            "Label": ["Tidak Selamat (0)", "Selamat (1)"],
            "Jumlah": [not_survived_count, survived_count],
            "Persentase (%)": [
                round((not_survived_count / n_rows) * 100, 2) if n_rows > 0 else 0.0,
                survival_rate,
            ],
        })

    numeric_desc = df.describe().T.round(2)
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    categorical_desc = (
        df[categorical_cols].describe().T if len(categorical_cols) > 0 else pd.DataFrame()
    )

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_duplicates": n_duplicates,
        "total_missing_cells": int(missing_count.sum()),
        "column_info": column_info,
        "missing_df": missing_df,
        "target_summary": target_summary,
        "survived_count": survived_count,
        "not_survived_count": not_survived_count,
        "survival_rate": survival_rate,
        "numeric_desc": numeric_desc,
        "categorical_desc": categorical_desc,
        "head": df.head(5),
    }


def get_attribute_dictionary() -> pd.DataFrame:
    """Mengembalikan tabel kamus atribut dataset Titanic."""
    return ATTRIBUTE_DICTIONARY.copy()
