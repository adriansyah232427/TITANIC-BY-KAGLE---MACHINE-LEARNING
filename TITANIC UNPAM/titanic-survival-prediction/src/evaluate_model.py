"""
src/evaluate_model.py
Modul evaluasi performa model klasifikasi, visualisasi perbandingan metrik,
Confusion Matrix, ROC Curve, Feature Importance, dan pemilihan model terbaik secara objektif.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

COLOR_NAVY = "#0F2537"
COLOR_BLUE = "#2563EB"
COLOR_TEAL = "#0EA5E9"
COLOR_GREEN = "#10B981"
COLOR_AMBER = "#F59E0B"
COLOR_RED = "#EF4444"


METRIC_EXPLANATIONS: Dict[str, str] = {
    "Accuracy": (
        "Proporsi total prediksi yang benar (baik Selamat maupun Tidak Selamat) dibandingkan seluruh data uji. "
        "Mudah dipahami, tetapi bisa menyesatkan bila kelas target tidak seimbang."
    ),
    "Precision": (
        "Dari seluruh penumpang yang diprediksi **Selamat**, berapa persen yang benar-benar selamat. "
        "Precision tinggi berarti sedikit kesalahan *False Positive*."
    ),
    "Recall": (
        "Dari seluruh penumpang yang sebenarnya **Selamat**, berapa persen yang berhasil terdeteksi oleh model. "
        "Recall tinggi berarti sedikit penumpang selamat yang luput diprediksi (*False Negative*)."
    ),
    "F1-Score": (
        "Rata-rata harmonik dari Precision dan Recall. Menjadi metrik utama yang seimbang saat distribusi kelas "
        "tidak sepenuhnya 50:50 seperti pada dataset Titanic."
    ),
    "ROC-AUC": (
        "Luas di bawah kurva ROC (nilai 0.5 = tebakan acak, 1.0 = pemisahan sempurna). Mengukur kemampuan model "
        "membedakan kelas Selamat vs Tidak Selamat di berbagai ambang probabilitas."
    ),
}


def evaluate_single_model(
    model_name: str,
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Mengevaluasi satu model pipeline pada data testing tanpa data leakage."""
    y_pred = pipeline.predict(X_test)

    y_proba = None
    roc_auc = None
    fpr, tpr = None, None

    if hasattr(pipeline, "predict_proba"):
        try:
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            roc_auc = float(roc_auc_score(y_test, y_proba))
            fpr, tpr, _ = roc_curve(y_test, y_proba)
        except Exception:
            y_proba = None
            roc_auc = None
    elif hasattr(pipeline, "decision_function"):
        try:
            scores = pipeline.decision_function(X_test)
            roc_auc = float(roc_auc_score(y_test, scores))
            fpr, tpr, _ = roc_curve(y_test, scores)
        except Exception:
            roc_auc = None

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Tidak Selamat (0)", "Selamat (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.round(4)

    # Skor komposit untuk pemilihan model terbaik secara menyeluruh (bukan hanya Accuracy)
    if roc_auc is not None:
        composite_score = 0.40 * f1 + 0.30 * roc_auc + 0.20 * acc + 0.10 * rec
    else:
        composite_score = 0.50 * f1 + 0.35 * acc + 0.15 * rec

    return {
        "model_name": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4) if roc_auc is not None else np.nan,
        "Composite_Score": round(float(composite_score), 4),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "classification_report_df": report_df,
        "fpr": fpr.tolist() if fpr is not None else None,
        "tpr": tpr.tolist() if tpr is not None else None,
    }


def build_comparison_dataframe(eval_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Menggabungkan hasil evaluasi seluruh algoritma menjadi tabel perbandingan terurut."""
    rows = []
    for name, res in eval_results.items():
        rows.append({
            "Algoritma": name,
            "Accuracy": res["Accuracy"],
            "Precision": res["Precision"],
            "Recall": res["Recall"],
            "F1-Score": res["F1-Score"],
            "ROC-AUC": res["ROC-AUC"],
            "Skor Komposit": res["Composite_Score"],
        })
    df_comp = pd.DataFrame(rows).sort_values(
        by=["Skor Komposit", "F1-Score", "ROC-AUC", "Accuracy"],
        ascending=False,
    ).reset_index(drop=True)
    return df_comp


def select_best_model(eval_results: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    """
    Memilih model terbaik berdasarkan evaluasi menyeluruh (F1-Score, ROC-AUC, Accuracy, Recall)
    secara objektif dari hasil eksekusi aktual.
    """
    df_comp = build_comparison_dataframe(eval_results)
    best_row = df_comp.iloc[0]
    best_name = str(best_row["Algoritma"])

    roc_text = (
        f", ROC-AUC **{best_row['ROC-AUC']:.4f}**"
        if pd.notna(best_row["ROC-AUC"])
        else ""
    )
    explanation = (
        f"Berdasarkan evaluasi menyeluruh pada data testing (20% stratified split), model terbaik adalah "
        f"**{best_name}** dengan **F1-Score {best_row['F1-Score']:.4f}**, **Accuracy {best_row['Accuracy']:.4f}**, "
        f"**Precision {best_row['Precision']:.4f}**, **Recall {best_row['Recall']:.4f}**{roc_text}, "
        f"serta **Skor Komposit {best_row['Skor Komposit']:.4f}**. Pemilihan tidak hanya melihat Accuracy, "
        f"melainkan keseimbangan F1-Score dan ROC-AUC karena distribusi kelas target Titanic tidak seimbang sempurna."
    )
    return best_name, explanation


def interpret_confusion_matrix(res: Dict[str, Any]) -> Dict[str, str]:
    """Menghasilkan interpretasi bahasa Indonesia untuk TP, TN, FP, FN dari hasil evaluasi."""
    return {
        "True Negative (TN)": (
            f"**{res['tn']} penumpang** — Aktual *Tidak Selamat* dan diprediksi tepat sebagai *Tidak Selamat*."
        ),
        "True Positive (TP)": (
            f"**{res['tp']} penumpang** — Aktual *Selamat* dan diprediksi tepat sebagai *Selamat*."
        ),
        "False Positive (FP)": (
            f"**{res['fp']} penumpang** — Aktual *Tidak Selamat*, tetapi keliru diprediksi *Selamat* (Kesalahan Tipe I)."
        ),
        "False Negative (FN)": (
            f"**{res['fn']} penumpang** — Aktual *Selamat*, tetapi keliru diprediksi *Tidak Selamat* (Kesalahan Tipe II)."
        ),
    }


def plot_accuracy_comparison(df_comp: pd.DataFrame) -> go.Figure:
    """Grafik batang perbandingan Accuracy antar algoritma."""
    fig = px.bar(
        df_comp,
        x="Algoritma",
        y="Accuracy",
        text=df_comp["Accuracy"].apply(lambda v: f"{v*100:.2f}%"),
        color="Accuracy",
        color_continuous_scale=["#93C5FD", "#2563EB", "#0F2537"],
    )
    fig.update_traces(textposition="outside", width=0.55)
    fig.update_layout(
        title=dict(text="Perbandingan Accuracy Antar Algoritma (Data Testing)", font=dict(size=16, color=COLOR_NAVY)),
        xaxis_title="Algoritma Machine Learning",
        yaxis_title="Accuracy",
        yaxis=dict(range=[0, 1.08]),
        plot_bgcolor="rgba(255,255,255,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_metrics_comparison(df_comp: pd.DataFrame) -> go.Figure:
    """Grafik perbandingan Precision, Recall, dan F1-Score seluruh algoritma."""
    melted = df_comp.melt(
        id_vars="Algoritma",
        value_vars=["Precision", "Recall", "F1-Score"],
        var_name="Metrik",
        value_name="Skor",
    )
    fig = px.bar(
        melted,
        x="Algoritma",
        y="Skor",
        color="Metrik",
        barmode="group",
        text=melted["Skor"].apply(lambda v: f"{v:.3f}"),
        color_discrete_map={
            "Precision": COLOR_BLUE,
            "Recall": COLOR_GREEN,
            "F1-Score": COLOR_NAVY,
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        title=dict(text="Perbandingan Precision, Recall, dan F1-Score Antar Algoritma", font=dict(size=16, color=COLOR_NAVY)),
        xaxis_title="Algoritma Machine Learning",
        yaxis_title="Skor (0 - 1)",
        yaxis=dict(range=[0, 1.10]),
        plot_bgcolor="rgba(255,255,255,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=65, b=40),
    )
    return fig


def plot_confusion_matrix_plotly(cm_matrix: List[List[int]], model_name: str) -> go.Figure:
    """Menampilkan Confusion Matrix interaktif untuk satu model."""
    cm = np.array(cm_matrix)
    labels = ["Tidak Selamat (0)", "Selamat (1)"]
    annotations = [
        [f"TN: {cm[0, 0]}", f"FP: {cm[0, 1]}"],
        [f"FN: {cm[1, 0]}", f"TP: {cm[1, 1]}"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=annotations,
            texttemplate="%{text}",
            textfont=dict(size=14),
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=dict(text=f"Confusion Matrix — {model_name}", font=dict(size=15, color=COLOR_NAVY)),
        xaxis_title="Prediksi Model",
        yaxis_title="Nilai Aktual",
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def plot_roc_curves(eval_results: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Menampilkan kurva ROC perbandingan seluruh model yang mendukung probabilitas."""
    fig = go.Figure()
    palette = [COLOR_BLUE, COLOR_GREEN, COLOR_AMBER, COLOR_RED]

    for idx, (name, res) in enumerate(eval_results.items()):
        if res.get("fpr") is not None and res.get("tpr") is not None:
            auc_val = res.get("ROC-AUC", 0.0)
            fig.add_trace(
                go.Scatter(
                    x=res["fpr"],
                    y=res["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.4f})",
                    line=dict(width=2.6, color=palette[idx % len(palette)]),
                )
            )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.50)",
            line=dict(dash="dash", color="#94A3B8", width=1.8),
        )
    )

    fig.update_layout(
        title=dict(text="ROC Curve Perbandingan Seluruh Algoritma", font=dict(size=16, color=COLOR_NAVY)),
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall / Sensitivity)",
        plot_bgcolor="rgba(255,255,255,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(x=0.52, y=0.06, bgcolor="rgba(255,255,255,0.85)"),
        margin=dict(l=45, r=25, t=60, b=45),
    )
    return fig


def extract_feature_importance(pipeline) -> Optional[pd.DataFrame]:
    """
    Mengekstrak Feature Importance dari pipeline yang model akhirnya mendukung `feature_importances_`
    (seperti Random Forest atau Decision Tree).
    """
    if pipeline is None or not hasattr(pipeline, "named_steps"):
        return None

    model = pipeline.named_steps.get("model")
    preprocessor = pipeline.named_steps.get("preprocessor")

    if model is None or preprocessor is None or not hasattr(model, "feature_importances_"):
        return None

    ct = preprocessor.named_steps.get("column_transformer")
    if ct is None:
        return None

    feature_names = list(ct.get_feature_names_out())
    importances = model.feature_importances_

    if len(feature_names) != len(importances):
        return None

    fi_df = pd.DataFrame({
        "Fitur": feature_names,
        "Importance": importances,
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    fi_df["Persentase (%)"] = (fi_df["Importance"] * 100).round(2)
    fi_df["Ranking"] = range(1, len(fi_df) + 1)
    return fi_df[["Ranking", "Fitur", "Importance", "Persentase (%)"]]


def plot_feature_importance(fi_df: pd.DataFrame, model_name: str, top_n: int = 12) -> go.Figure:
    """Membuat grafik horizontal Feature Importance untuk Top-N fitur paling berpengaruh."""
    top_df = fi_df.head(top_n).sort_values(by="Importance", ascending=True)
    fig = px.bar(
        top_df,
        x="Persentase (%)",
        y="Fitur",
        orientation="h",
        text=top_df["Persentase (%)"].apply(lambda v: f"{v:.2f}%"),
        color="Persentase (%)",
        color_continuous_scale=["#93C5FD", "#2563EB", "#0F2537"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        title=dict(
            text=f"Top {min(top_n, len(fi_df))} Feature Importance — {model_name}",
            font=dict(size=16, color=COLOR_NAVY),
        ),
        xaxis_title="Kontribusi Kepentingan Fitur (%)",
        yaxis_title="Fitur Model",
        plot_bgcolor="rgba(255,255,255,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        margin=dict(l=140, r=40, t=60, b=40),
    )
    return fig
