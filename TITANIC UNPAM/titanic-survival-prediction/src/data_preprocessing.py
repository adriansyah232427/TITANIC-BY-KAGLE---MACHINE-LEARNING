"""
src/data_preprocessing.py
Modul Data Cleaning, Feature Engineering, dan ColumnTransformer Pipeline Anti-Data Leakage.
"""

from typing import Dict, Any, List, Tuple
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "FarePerPerson",
]

CATEGORICAL_FEATURES: List[str] = [
    "Sex",
    "Embarked",
    "Title",
    "Deck",
]

RAW_REQUIRED_COLUMNS: List[str] = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked",
]

TITLE_MAPPING: Dict[str, str] = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}


def extract_title_from_name(name_val: Any) -> str:
    """Mengekstrak gelar sosial (Title) dari kolom Name."""
    if pd.isna(name_val):
        return "Rare"
    text = str(name_val)
    match = re.search(r",\s*([^\.]+)\.", text)
    if not match:
        return "Rare"
    raw_title = match.group(1).strip()
    return TITLE_MAPPING.get(raw_title, "Rare")


def extract_deck_from_cabin(cabin_val: Any) -> str:
    """Mengekstrak huruf dek kapal dari kolom Cabin; nilai kosong menjadi 'Unknown'."""
    if pd.isna(cabin_val):
        return "Unknown"
    text = str(cabin_val).strip()
    if not text or text.lower() in {"nan", "none", "unknown"}:
        return "Unknown"
    first_char = text[0].upper()
    if first_char in {"A", "B", "C", "D", "E", "F", "G"}:
        return first_char
    return "Other"


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer kustom Scikit-Learn untuk melakukan feature engineering secara deterministik
    di dalam Pipeline agar terhindar dari data leakage dan konsisten antara training,
    testing, prediksi tunggal, dan batch prediction.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # Pastikan tipe numerik aman pada kolom dasar
        for col in ["Pclass", "Age", "SibSp", "Parch", "Fare"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = np.nan

        # 1. FamilySize = SibSp + Parch + 1
        sibsp_clean = df["SibSp"].fillna(0)
        parch_clean = df["Parch"].fillna(0)
        df["FamilySize"] = (sibsp_clean + parch_clean + 1).clip(lower=1)

        # 2. IsAlone (1 jika bepergian sendiri, 0 jika bersama keluarga)
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

        # 3. Title (jika kolom Title sudah disediakan langsung oleh form, gunakan; jika tidak ekstrak dari Name)
        if "Title" in df.columns and df["Title"].notna().any():
            df["Title"] = df["Title"].apply(
                lambda v: TITLE_MAPPING.get(str(v).strip(), str(v).strip())
                if pd.notna(v) and str(v).strip() in {"Mr", "Mrs", "Miss", "Master", "Rare", "Mlle", "Ms", "Mme"}
                else "Rare"
            )
        elif "Name" in df.columns:
            df["Title"] = df["Name"].apply(extract_title_from_name)
        else:
            # Fallback berbasis Sex bila Name tidak tersedia pada batch CSV kustom
            df["Title"] = df["Sex"].map({"male": "Mr", "female": "Miss"}).fillna("Rare")

        # 4. Deck (ekstrak dari Cabin atau gunakan kolom Deck jika sudah diberikan oleh form)
        if "Deck" in df.columns and df["Deck"].notna().any():
            df["Deck"] = df["Deck"].apply(
                lambda v: str(v).strip().upper()
                if pd.notna(v) and str(v).strip().upper() in {"A", "B", "C", "D", "E", "F", "G"}
                else ("Other" if pd.notna(v) and str(v).strip().lower() == "other" else "Unknown")
            )
        elif "Cabin" in df.columns:
            df["Deck"] = df["Cabin"].apply(extract_deck_from_cabin)
        else:
            df["Deck"] = "Unknown"

        # 5. FarePerPerson (biarkan NaN jika Fare kosong agar imputasi median dipelajari hanya dari training set)
        df["FarePerPerson"] = np.where(
            df["Fare"].notna(),
            df["Fare"] / df["FamilySize"],
            np.nan,
        )

        # Normalisasi string kategorikal
        if "Sex" in df.columns:
            df["Sex"] = df["Sex"].astype(str).str.strip().str.lower().replace({"nan": np.nan, "none": np.nan, "": np.nan})
        else:
            df["Sex"] = np.nan

        if "Embarked" in df.columns:
            df["Embarked"] = df["Embarked"].astype(str).str.strip().str.upper().replace({"NAN": np.nan, "NONE": np.nan, "": np.nan})
        else:
            df["Embarked"] = np.nan

        # Pilih hanya fitur hasil rekayasa (PassengerId, Survived, Name, Ticket, Cabin otomatis tersingkir)
        selected_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        return df[selected_cols]


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """
    Membangun Pipeline preprocessing lengkap (Feature Engineering + ColumnTransformer).
    Seluruh parameter imputasi, encoding, dan scaling hanya dipelajari dari data training.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(steps=[
        ("feature_engineering", TitanicFeatureEngineer()),
        ("column_transformer", column_transformer),
    ])


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, int]:
    """
    Menghapus duplikat, memisahkan fitur mentah X (tanpa PassengerId & Survived) dan target y,
    lalu membagi data secara stratified 80% training dan 20% testing.
    """
    if "Survived" not in df.columns:
        raise ValueError("Kolom target 'Survived' tidak ditemukan dalam dataset.")

    df_clean = df.drop_duplicates().copy()
    duplicates_removed = int(len(df) - len(df_clean))

    # Pastikan target bersih dari NaN
    df_clean = df_clean.dropna(subset=["Survived"]).copy()
    y = df_clean["Survived"].astype(int)

    # PassengerId & Survived TIDAK boleh masuk ke fitur X
    drop_cols = [c for c in ["Survived", "PassengerId"] if c in df_clean.columns]
    X = df_clean.drop(columns=drop_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, duplicates_removed


def get_preprocessing_comparison(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Menghasilkan perbandingan dataset SEBELUM dan SESUDAH preprocessing.
    Fit dilakukan HANYA pada data training (80%) untuk menjaga prinsip anti-data leakage.
    """
    X_train, X_test, y_train, y_test, duplicates_removed = prepare_train_test_data(df)

    # 1. Tahap Feature Engineering saja (untuk inspeksi fitur turunan yang mudah dibaca manusia)
    fe = TitanicFeatureEngineer()
    X_train_fe = fe.fit_transform(X_train)

    # 2. Tahap Preprocessing Penuh (Imputasi + OneHotEncoder + StandardScaler)
    preprocessor = build_preprocessor(scale_numeric=True)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = list(
        preprocessor.named_steps["column_transformer"].get_feature_names_out()
    )

    df_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index,
    )
    df_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index,
    )

    # Nilai imputasi yang dipelajari HANYA dari data training
    ct = preprocessor.named_steps["column_transformer"]
    num_imputer = ct.named_transformers_["num"].named_steps["imputer"]
    cat_imputer = ct.named_transformers_["cat"].named_steps["imputer"]

    learned_imputations = {
        "Age (Median Train)": round(float(num_imputer.statistics_[NUMERIC_FEATURES.index("Age")]), 2),
        "Fare (Median Train)": round(float(num_imputer.statistics_[NUMERIC_FEATURES.index("Fare")]), 2),
        "FarePerPerson (Median Train)": round(float(num_imputer.statistics_[NUMERIC_FEATURES.index("FarePerPerson")]), 2),
        "Embarked (Modus Train)": str(cat_imputer.statistics_[CATEGORICAL_FEATURES.index("Embarked")]),
        "Sex (Modus Train)": str(cat_imputer.statistics_[CATEGORICAL_FEATURES.index("Sex")]),
    }

    comparison_table = pd.DataFrame([
        {
            "Aspek": "Jumlah Baris Total (Training / Testing)",
            "Sebelum Preprocessing": f"{len(df)} ({len(X_train)} / {len(X_test)})",
            "Sesudah Preprocessing": f"{len(X_train) + len(X_test)} ({len(df_train_processed)} / {len(df_test_processed)})",
        },
        {
            "Aspek": "Jumlah Kolom Fitur (X)",
            "Sebelum Preprocessing": f"{df.shape[1] - 1} kolom mentah (termasuk ID, Name, Ticket, Cabin)",
            "Sesudah Preprocessing": f"{len(feature_names)} fitur numerik hasil engineering & One-Hot Encoding",
        },
        {
            "Aspek": "Total Missing Values pada Fitur (Train)",
            "Sebelum Preprocessing": int(X_train.isnull().sum().sum()),
            "Sesudah Preprocessing": int(df_train_processed.isnull().sum().sum()),
        },
        {
            "Aspek": "Total Missing Values pada Fitur (Test)",
            "Sebelum Preprocessing": int(X_test.isnull().sum().sum()),
            "Sesudah Preprocessing": int(df_test_processed.isnull().sum().sum()),
        },
        {
            "Aspek": "Jumlah Duplikat Dihapus",
            "Sebelum Preprocessing": int(df.duplicated().sum()),
            "Sesudah Preprocessing": f"0 ({duplicates_removed} dihapus)",
        },
        {
            "Aspek": "Tipe Data Fitur",
            "Sebelum Preprocessing": "Campuran int, float, object (teks & kategorikal)",
            "Sesudah Preprocessing": "100% Numerik (float64) siap diproses seluruh algoritma ML",
        },
    ])

    return {
        "raw_head": df.head(8),
        "fe_head": X_train_fe.head(8),
        "processed_train_head": df_train_processed.head(8).round(3),
        "feature_names": feature_names,
        "comparison_table": comparison_table,
        "learned_imputations": learned_imputations,
        "train_shape": df_train_processed.shape,
        "test_shape": df_test_processed.shape,
    }
