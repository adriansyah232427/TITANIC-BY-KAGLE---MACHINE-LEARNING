"""
src/train_model.py
Modul pelatihan empat algoritma Machine Learning (Decision Tree, Random Forest,
Support Vector Machine, dan Gaussian Naive Bayes) menggunakan Pipeline anti-data leakage,
hyperparameter tuning berbasis Stratified Cross-Validation, evaluasi testing,
dan penyimpanan model terbaik menggunakan Joblib beserta metadata versi library.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Callable
import json
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import load_titanic_data
from src.data_preprocessing import build_preprocessor, prepare_train_test_data
from src.evaluate_model import (
    build_comparison_dataframe,
    evaluate_single_model,
    extract_feature_importance,
    select_best_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


ALGORITHM_INFO: Dict[str, Dict[str, str]] = {
    "Decision Tree": {
        "konsep": "Model klasifikasi berbasis struktur pohon keputusan (mengacu konsep C4.5 / Entropy & Gini pada Bab 4).",
        "cara_kerja": "Mempartisi data secara rekursif memilih fitur dengan Information Gain / penurunan impurity tertinggi hingga terbentuk simpul daun kelas.",
        "kelebihan": "Sangat mudah diinterpretasikan, tidak wajib feature scaling, mampu menangkap hubungan non-linear.",
        "kekurangan": "Rentan overfitting jika kedalaman pohon tidak dibatasi (perlu pruning / max_depth).",
        "alasan": "Digunakan sebagai baseline pohon keputusan tunggal untuk melihat aturan pemisahan langsung antar fitur Titanic.",
    },
    "Random Forest": {
        "konsep": "Algoritma ensemble learning yang menggabungkan banyak pohon keputusan melalui teknik bootstrap dan voting mayoritas (Bab 5).",
        "cara_kerja": "Melatih banyak Decision Tree pada subset sampel (bagging) dan subset fitur acak, lalu menggabungkan prediksi seluruh pohon.",
        "kelebihan": "Akurasi dan generalisasi sangat baik, tahan terhadap outlier/noise, serta menyediakan peringkat Feature Importance.",
        "kekurangan": "Lebih kompleks dan membutuhkan komputasi lebih besar dibanding satu pohon keputusan.",
        "alasan": "Kandidat kuat untuk data tabular heterogen seperti Titanic dengan interaksi non-linear antara Sex, Pclass, Age, dan FamilySize.",
    },
    "Support Vector Machine (SVM)": {
        "konsep": "Pengklasifikasi diskriminatif yang mencari hyperplane pemisah dengan margin maksimum antar kelas (Bab 3).",
        "cara_kerja": "Memetakan fitur terstandarisasi ke ruang dimensi lebih tinggi via fungsi kernel (RBF/Linear) untuk menemukan batas keputusan optimal.",
        "kelebihan": "Sangat efektif pada ruang fitur berdimensi menengah hasil One-Hot Encoding dan tangguh terhadap overfitting dengan regularisasi C.",
        "kekurangan": "Sensitif terhadap skala fitur (wajib StandardScaler) dan interpretabilitas bobot non-linear lebih rendah.",
        "alasan": "Cocok menguji pemisahan margin maksimum setelah fitur kategorikal Titanic di-encode menjadi ruang numerik.",
    },
    "Gaussian Naive Bayes": {
        "konsep": "Pengklasifikasi probabilistik berbasis Teorema Bayes dengan asumsi distribusi Gaussian dan independensi antarfitur (Bab 7).",
        "cara_kerja": "Menghitung probabilitas posterior tiap kelas dari mean dan varians setiap fitur pada data training.",
        "kelebihan": "Sangat cepat dilatih, ringan memori, dan bekerja baik sebagai pembanding probabilistik.",
        "kekurangan": "Asumsi independensi fitur sering tidak terpenuhi sepenuhnya (misalnya Pclass dan Fare berkorelasi).",
        "alasan": "Memberikan tolok ukur keluarga model probabilistik murni yang cepat untuk dibandingkan dengan model pohon dan margin.",
    },
}


def get_library_versions() -> Dict[str, str]:
    """Mencatat versi Python dan library utama yang digunakan saat melatih model."""
    versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import streamlit as st
        versions["streamlit"] = st.__version__
    except Exception:
        versions["streamlit"] = "not-installed-in-cli"
    return versions


def build_model_specs(custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Menyiapkan konfigurasi 4 Pipeline algoritma dan grid hyperparameter tuning yang masuk akal.
    """
    cp = custom_params or {}

    return {
        "Decision Tree": {
            "pipeline": Pipeline(steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeClassifier(
                    criterion=cp.get("dt_criterion", "entropy"),
                    max_depth=cp.get("dt_max_depth", 5),
                    min_samples_split=cp.get("dt_min_samples_split", 6),
                    random_state=42,
                )),
            ]),
            "param_grid": {
                "model__criterion": ["entropy", "gini"],
                "model__max_depth": [3, 4, 5, 6, 8],
                "model__min_samples_split": [2, 5, 10],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline(steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("model", RandomForestClassifier(
                    n_estimators=cp.get("rf_n_estimators", 150),
                    max_depth=cp.get("rf_max_depth", 7),
                    min_samples_split=cp.get("rf_min_samples_split", 4),
                    random_state=42,
                    n_jobs=-1,
                )),
            ]),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 7, 10, None],
                "model__min_samples_split": [2, 5],
            },
        },
        "Support Vector Machine (SVM)": {
            "pipeline": Pipeline(steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("model", SVC(
                    C=cp.get("svm_c", 1.0),
                    kernel=cp.get("svm_kernel", "rbf"),
                    gamma="scale",
                    probability=True,
                    random_state=42,
                )),
            ]),
            "param_grid": {
                "model__C": [0.5, 1.0, 2.0, 5.0],
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", "auto"],
            },
        },
        "Gaussian Naive Bayes": {
            "pipeline": Pipeline(steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("model", GaussianNB(
                    var_smoothing=cp.get("nb_var_smoothing", 1e-8),
                )),
            ]),
            "param_grid": {
                "model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1],
            },
        },
    }


def train_and_evaluate_all_models(
    df: pd.DataFrame,
    use_cv_tuning: bool = True,
    custom_params: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Melatih 4 algoritma Machine Learning dengan pembagian 80% Training / 20% Testing (stratify=y, random_state=42),
    mengevaluasi seluruhnya pada data testing, memilih model terbaik secara objektif, dan menyimpan dengan Joblib.
    """
    X_train, X_test, y_train, y_test, duplicates_removed = prepare_train_test_data(
        df, test_size=0.20, random_state=42
    )

    specs = build_model_specs(custom_params=custom_params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    trained_models: Dict[str, Pipeline] = {}
    eval_results: Dict[str, Dict[str, Any]] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}
    cv_scores_map: Dict[str, Optional[float]] = {}

    model_names = list(specs.keys())
    total_steps = len(model_names)

    for idx, name in enumerate(model_names):
        if progress_callback:
            progress_callback(idx / total_steps, f"Melatih model {name} ({idx + 1}/{total_steps})...")

        base_pipeline = specs[name]["pipeline"]

        if use_cv_tuning:
            grid = GridSearchCV(
                estimator=base_pipeline,
                param_grid=specs[name]["param_grid"],
                cv=cv,
                scoring="f1",
                n_jobs=-1,
                refit=True,
            )
            grid.fit(X_train, y_train)
            fitted_pipeline = grid.best_estimator_
            best_params_map[name] = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
            cv_scores_map[name] = round(float(grid.best_score_), 4)
        else:
            fitted_pipeline = base_pipeline.fit(X_train, y_train)
            best_params_map[name] = {
                k: str(v) for k, v in fitted_pipeline.named_steps["model"].get_params().items()
                if k in {"criterion", "max_depth", "min_samples_split", "n_estimators", "C", "kernel", "gamma", "var_smoothing"}
            }
            cv_scores_map[name] = None

        trained_models[name] = fitted_pipeline
        eval_results[name] = evaluate_single_model(name, fitted_pipeline, X_test, y_test)

    if progress_callback:
        progress_callback(0.95, "Menyusun perbandingan metrik & memilih model terbaik...")

    comparison_df = build_comparison_dataframe(eval_results)
    best_model_name, best_model_explanation = select_best_model(eval_results)
    best_pipeline = trained_models[best_model_name]

    # Feature importance dari model berbasis pohon (prioritaskan model terbaik jika mendukung, atau Random Forest)
    fi_dict: Dict[str, pd.DataFrame] = {}
    for tree_name in ["Random Forest", "Decision Tree"]:
        if tree_name in trained_models:
            fi_df = extract_feature_importance(trained_models[tree_name])
            if fi_df is not None:
                fi_dict[tree_name] = fi_df

    split_info = {
        "total_rows": int(len(X_train) + len(X_test)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_ratio": "80%",
        "test_ratio": "20%",
        "random_state": 42,
        "stratified": True,
        "duplicates_removed": duplicates_removed,
        "train_survival_rate": round(float(y_train.mean() * 100), 2),
        "test_survival_rate": round(float(y_test.mean() * 100), 2),
    }

    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_model_name": best_model_name,
        "best_model_explanation": best_model_explanation,
        "use_cv_tuning": use_cv_tuning,
        "split_info": split_info,
        "library_versions": get_library_versions(),
        "best_params": best_params_map,
        "cv_f1_scores": cv_scores_map,
        "comparison": comparison_df.to_dict(orient="records"),
        "evaluations": {
            name: {
                k: v for k, v in res.items() if k != "classification_report_df"
            }
            for name, res in eval_results.items()
        },
        "classification_reports": {
            name: res["classification_report_df"].to_dict(orient="index")
            for name, res in eval_results.items()
        },
        "feature_importances": {
            name: fi_df.to_dict(orient="records") for name, fi_df in fi_dict.items()
        },
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, BEST_MODEL_PATH)
        joblib.dump(trained_models, ALL_MODELS_PATH)
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    if progress_callback:
        progress_callback(1.0, f"Training selesai! Model terbaik: {best_model_name}")

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "best_model_explanation": best_model_explanation,
        "trained_models": trained_models,
        "eval_results": eval_results,
        "comparison_df": comparison_df,
        "feature_importances": fi_dict,
        "split_info": split_info,
        "metadata": metadata,
    }


def load_saved_best_model() -> Optional[Pipeline]:
    """Memuat pipeline model terbaik dari models/best_model.joblib."""
    if not BEST_MODEL_PATH.exists():
        return None
    return joblib.load(BEST_MODEL_PATH)


def load_saved_metadata() -> Optional[Dict[str, Any]]:
    """Memuat metadata evaluasi dan versi library dari models/model_metadata.json."""
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    print("=" * 70)
    print("TRAINING 4 ALGORITMA MACHINE LEARNING — TITANIC SURVIVAL PREDICTION")
    print("=" * 70)
    df_titanic = load_titanic_data()
    output = train_and_evaluate_all_models(
        df=df_titanic,
        use_cv_tuning=True,
        save_artifacts=True,
        progress_callback=lambda pct, msg: print(f"[{int(pct*100):3d}%] {msg}"),
    )
    print("\n--- TABEL PERBANDINGAN PERFORMA MODEL (DATA TESTING 20%) ---")
    print(output["comparison_df"].to_string(index=False))
    print("\n--- MODEL TERBAIK ---")
    print(output["best_model_name"])
    print(output["best_model_explanation"])
    print(f"\nModel tersimpan di: {BEST_MODEL_PATH}")
    print(f"Metadata tersimpan di: {METADATA_PATH}")
