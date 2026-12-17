"""
src/prediction.py
Modul inferensi prediksi keselamatan penumpang secara tunggal (Single Prediction)
maupun massal melalui unggah CSV (Batch Prediction) menggunakan Pipeline tersimpan.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.data_preprocessing import RAW_REQUIRED_COLUMNS

COLOR_NAVY = "#0F2537"
COLOR_SURVIVED = "#10B981"
COLOR_NOT_SURVIVED = "#EF4444"


def build_single_passenger_dataframe(
    pclass: int,
    sex: str,
    age: float,
    sibsp: int,
    parch: int,
    fare: float,
    embarked: str,
    title: str = "Mr",
    deck: str = "Unknown",
    name: str = "",
) -> pd.DataFrame:
    """
    Menyusun 1 baris DataFrame mentah yang sepenuhnya konsisten dengan skema Pipeline model.
    """
    clean_name = name.strip() if name and name.strip() else f"Passenger, {title}. Sample"
    cabin_val = np.nan if deck in {"Unknown", "", None} else f"{deck}10"

    return pd.DataFrame([{
        "Pclass": int(pclass),
        "Name": clean_name,
        "Sex": str(sex).strip().lower(),
        "Age": float(age),
        "SibSp": int(sibsp),
        "Parch": int(parch),
        "Ticket": "SINGLE_INPUT",
        "Fare": float(fare),
        "Cabin": cabin_val,
        "Embarked": str(embarked).strip().upper(),
        "Title": str(title).strip(),
        "Deck": str(deck).strip(),
    }])


def predict_single_passenger(pipeline, passenger_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Melakukan prediksi keselamatan satu penumpang beserta probabilitas dan interpretasi profil.
    """
    pred_class = int(pipeline.predict(passenger_df)[0])
    status = "SELAMAT" if pred_class == 1 else "TIDAK SELAMAT"

    prob_not_survived = None
    prob_survived = None

    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(passenger_df)[0]
            prob_not_survived = round(float(probs[0]) * 100, 2)
            prob_survived = round(float(probs[1]) * 100, 2)
        except Exception:
            pass

    row = passenger_df.iloc[0]
    family_size = int(row["SibSp"]) + int(row["Parch"]) + 1
    is_alone = 1 if family_size == 1 else 0
    fare_per_person = round(float(row["Fare"]) / family_size, 2)

    # Interpretasi kontekstual berbasis profil input penumpang (non-kausal)
    factors: List[str] = []
    if row["Sex"] == "female":
        factors.append("Jenis kelamin **Perempuan** secara historis berasosiasi kuat dengan peluang keselamatan lebih tinggi.")
    else:
        factors.append("Jenis kelamin **Laki-laki** secara historis memiliki proporsi keselamatan jauh lebih rendah dibanding perempuan.")

    if int(row["Pclass"]) == 1:
        factors.append("Tiket **Kelas 1** berasosiasi dengan akses dek atas yang lebih dekat ke sekoci.")
    elif int(row["Pclass"]) == 2:
        factors.append("Tiket **Kelas 2** berada pada tingkat peluang keselamatan menengah.")
    else:
        factors.append("Tiket **Kelas 3** secara historis memiliki tingkat keselamatan paling rendah.")

    if float(row["Age"]) <= 12:
        factors.append(f"Usia **{row['Age']:.1f} tahun (anak-anak)** sejalan dengan prioritas evakuasi anak.")
    elif float(row["Age"]) >= 60:
        factors.append(f"Usia **{row['Age']:.1f} tahun (lansia)** menghadapi tantangan mobilitas lebih tinggi saat evakuasi.")

    if family_size == 1:
        factors.append("Bepergian **sendirian (`IsAlone = 1`)** memiliki rata-rata keselamatan lebih rendah dibanding keluarga kecil (2–4 orang).")
    elif 2 <= family_size <= 4:
        factors.append(f"Ukuran keluarga **{family_size} orang** berada pada rentang keluarga kecil yang historisnya memiliki tingkat keselamatan lebih tinggi.")
    else:
        factors.append(f"Ukuran keluarga besar (**{family_size} orang**) cenderung mengalami kesulitan koordinasi saat evakuasi.")

    confidence_note = ""
    if prob_survived is not None:
        max_p = max(prob_survived, prob_not_survived)
        if max_p >= 80:
            confidence_note = f"Tingkat keyakinan model tergolong **tinggi ({max_p:.2f}%)**."
        elif max_p >= 60:
            confidence_note = f"Tingkat keyakinan model tergolong **menengah ({max_p:.2f}%)**."
        else:
            confidence_note = f"Tingkat keyakinan model tergolong **dekat ambang batas ({max_p:.2f}%)**, sehingga profil penumpang cukup ambivalen."

    return {
        "prediction": pred_class,
        "status": status,
        "prob_not_survived": prob_not_survived,
        "prob_survived": prob_survived,
        "derived_features": {
            "FamilySize": family_size,
            "IsAlone": "Ya (Sendiri)" if is_alone == 1 else "Tidak (Bersama Keluarga)",
            "FarePerPerson": f"£{fare_per_person:.2f}",
            "Title": row.get("Title", "-"),
            "Deck": row.get("Deck", "Unknown"),
        },
        "confidence_note": confidence_note,
        "factors": factors,
    }


def plot_prediction_probability(prob_not_survived: float, prob_survived: float) -> go.Figure:
    """Visualisasi bar horizontal probabilitas kelas hasil prediksi tunggal."""
    fig = go.Figure(
        data=[
            go.Bar(
                y=["Tidak Selamat (0)", "Selamat (1)"],
                x=[prob_not_survived, prob_survived],
                orientation="h",
                text=[f"{prob_not_survived:.2f}%", f"{prob_survived:.2f}%"],
                textposition="outside",
                marker_color=[COLOR_NOT_SURVIVED, COLOR_SURVIVED],
                width=0.5,
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Probabilitas Prediksi Keselamatan Penumpang", font=dict(size=15, color=COLOR_NAVY)),
        xaxis_title="Probabilitas (%)",
        xaxis=dict(range=[0, 115]),
        plot_bgcolor="rgba(255,255,255,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=130, r=40, t=55, b=40),
        height=260,
    )
    return fig


def validate_batch_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
    """
    Memvalidasi struktur kolom CSV untuk Batch Prediction.
    Mengembalikan (is_valid, missing_required_cols, warnings).
    """
    if df is None or df.empty:
        return False, ["Dataset kosong (0 baris)"], []

    missing_required = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    warnings: List[str] = []

    if "Name" not in df.columns and "Title" not in df.columns:
        warnings.append(
            "Kolom `Name` tidak ditemukan; fitur `Title` akan diperkirakan otomatis dari `Sex`."
        )
    if "Cabin" not in df.columns and "Deck" not in df.columns:
        warnings.append(
            "Kolom `Cabin` tidak ditemukan; fitur `Deck` akan diisi nilai `'Unknown'` secara otomatis."
        )

    is_valid = len(missing_required) == 0
    return is_valid, missing_required, warnings


def predict_batch_dataframe(pipeline, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Menjalankan prediksi massal pada seluruh baris DataFrame CSV menggunakan Pipeline tersimpan.
    """
    input_df = df.copy()
    # Pastikan target tidak ikut masuk apabila pengguna mengunggah file yang masih memiliki kolom Survived
    feature_df = input_df.drop(columns=[c for c in ["Survived", "PassengerId"] if c in input_df.columns])

    preds = pipeline.predict(feature_df)
    result_df = input_df.copy()
    result_df["Predicted_Survived"] = preds.astype(int)
    result_df["Status_Keselamatan"] = result_df["Predicted_Survived"].map({
        0: "TIDAK SELAMAT",
        1: "SELAMAT",
    })

    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(feature_df)
            result_df["Prob_Tidak_Selamat (%)"] = (probs[:, 0] * 100).round(2)
            result_df["Prob_Selamat (%)"] = (probs[:, 1] * 100).round(2)
        except Exception:
            pass

    total = len(result_df)
    n_survived = int((result_df["Predicted_Survived"] == 1).sum())
    n_not_survived = int((result_df["Predicted_Survived"] == 0).sum())
    pct_survived = round((n_survived / total) * 100, 2) if total > 0 else 0.0

    summary = {
        "total": total,
        "predicted_survived": n_survived,
        "predicted_not_survived": n_not_survived,
        "survival_rate": pct_survived,
    }
    return result_df, summary
