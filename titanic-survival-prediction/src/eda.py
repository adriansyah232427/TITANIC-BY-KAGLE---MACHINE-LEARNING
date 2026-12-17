"""
src/eda.py
Modul Exploratory Data Analysis (EDA) lengkap dengan 10 visualisasi (Plotly, Matplotlib, Seaborn)
serta pembuatan insight analitis otomatis berdasarkan data aktual.
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go


# Palet warna konsisten bertema Navy, Biru, dan Semantik Keselamatan
COLOR_NAVY = "#0F2537"
COLOR_BLUE = "#2563EB"
COLOR_LIGHT_BLUE = "#60A5FA"
COLOR_SURVIVED = "#10B981"      # Hijau: Selamat (1)
COLOR_NOT_SURVIVED = "#EF4444"  # Merah: Tidak Selamat (0)
SURVIVAL_COLOR_MAP = {
    "Tidak Selamat": COLOR_NOT_SURVIVED,
    "Selamat": COLOR_SURVIVED,
}


def _prepare_eda_df(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom bantu keterbacaan untuk kebutuhan visualisasi EDA."""
    eda_df = df.copy()
    if "Survived" in eda_df.columns:
        eda_df["Status"] = eda_df["Survived"].map({0: "Tidak Selamat", 1: "Selamat"})
    if "Pclass" in eda_df.columns:
        eda_df["Kelas Tiket"] = eda_df["Pclass"].map({1: "Kelas 1 (Atas)", 2: "Kelas 2 (Menengah)", 3: "Kelas 3 (Bawah)"})
    if "Sex" in eda_df.columns:
        eda_df["Jenis Kelamin"] = eda_df["Sex"].map({"female": "Perempuan", "male": "Laki-laki"}).fillna(eda_df["Sex"])
    if "Embarked" in eda_df.columns:
        eda_df["Pelabuhan"] = eda_df["Embarked"].map({
            "C": "Cherbourg (C)",
            "Q": "Queenstown (Q)",
            "S": "Southampton (S)",
        }).fillna("Tidak Diketahui")
    if {"SibSp", "Parch"}.issubset(eda_df.columns):
        eda_df["FamilySize"] = eda_df["SibSp"].fillna(0) + eda_df["Parch"].fillna(0) + 1
    return eda_df


def _style_plotly(fig: go.Figure, title: str, x_title: str = "", y_title: str = "") -> go.Figure:
    """Menerapkan gaya layout konsisten pada seluruh grafik Plotly."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color=COLOR_NAVY)),
        xaxis_title=x_title,
        yaxis_title=y_title,
        plot_bgcolor="rgba(255,255,255,0.95)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color=COLOR_NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=25, t=65, b=45),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", linecolor="#CBD5E1")
    return fig


def plot_1_survival_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """1. Grafik jumlah penumpang selamat dan tidak selamat."""
    eda_df = _prepare_eda_df(df)
    counts = eda_df["Status"].value_counts().reindex(["Tidak Selamat", "Selamat"], fill_value=0).reset_index()
    counts.columns = ["Status", "Jumlah"]
    total = counts["Jumlah"].sum()
    counts["Persentase"] = (counts["Jumlah"] / total * 100).round(2) if total > 0 else 0.0
    counts["Label"] = counts.apply(lambda r: f"{r['Jumlah']} ({r['Persentase']}%)", axis=1)

    fig = px.bar(
        counts,
        x="Status",
        y="Jumlah",
        color="Status",
        text="Label",
        color_discrete_map=SURVIVAL_COLOR_MAP,
    )
    fig.update_traces(textposition="outside", width=0.5)
    fig = _style_plotly(
        fig,
        "1. Distribusi Jumlah Penumpang Selamat vs Tidak Selamat",
        "Status Keselamatan",
        "Jumlah Penumpang",
    )
    fig.update_layout(showlegend=False)

    n_surv = int(counts.loc[counts["Status"] == "Selamat", "Jumlah"].values[0])
    pct_surv = float(counts.loc[counts["Status"] == "Selamat", "Persentase"].values[0])
    n_not = int(counts.loc[counts["Status"] == "Tidak Selamat", "Jumlah"].values[0])
    pct_not = float(counts.loc[counts["Status"] == "Tidak Selamat", "Persentase"].values[0])

    insight = (
        f"Dari total **{total} penumpang**, sebanyak **{n_not} orang ({pct_not}%)** tercatat tidak selamat "
        f"dan **{n_surv} orang ({pct_surv}%)** berhasil selamat. Distribusi kelas target menunjukkan "
        f"ketidakseimbangan moderat (*moderate class imbalance*), sehingga evaluasi model tidak cukup hanya "
        f"mengandalkan Accuracy, tetapi perlu memperhatikan Precision, Recall, F1-Score, dan ROC-AUC."
    )
    return fig, insight


def plot_2_survival_by_sex(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """2. Survival berdasarkan jenis kelamin."""
    eda_df = _prepare_eda_df(df)
    grouped = eda_df.groupby(["Jenis Kelamin", "Status"]).size().reset_index(name="Jumlah")
    rates = eda_df.groupby("Jenis Kelamin")["Survived"].mean() * 100

    fig = px.bar(
        grouped,
        x="Jenis Kelamin",
        y="Jumlah",
        color="Status",
        barmode="group",
        text="Jumlah",
        color_discrete_map=SURVIVAL_COLOR_MAP,
    )
    fig.update_traces(textposition="outside")
    fig = _style_plotly(
        fig,
        "2. Perbandingan Keselamatan Berdasarkan Jenis Kelamin",
        "Jenis Kelamin",
        "Jumlah Penumpang",
    )

    f_rate = rates.get("Perempuan", 0.0)
    m_rate = rates.get("Laki-laki", 0.0)
    insight = (
        f"Tingkat keselamatan penumpang **Perempuan mencapai {f_rate:.2f}%**, jauh lebih tinggi dibandingkan "
        f"penumpang **Laki-laki sebesar {m_rate:.2f}%** (selisih {abs(f_rate - m_rate):.2f} poin persentase). "
        f"Pola ini sejalan dengan penerapan protokol evakuasi *'women and children first'* dan menjadikan "
        f"atribut `Sex` salah satu prediktor paling informatif."
    )
    return fig, insight


def plot_3_survival_by_pclass(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """3. Survival berdasarkan kelas tiket (Pclass)."""
    eda_df = _prepare_eda_df(df)
    order = ["Kelas 1 (Atas)", "Kelas 2 (Menengah)", "Kelas 3 (Bawah)"]
    grouped = eda_df.groupby(["Kelas Tiket", "Status"]).size().reset_index(name="Jumlah")
    rates = eda_df.groupby("Pclass")["Survived"].mean() * 100

    fig = px.bar(
        grouped,
        x="Kelas Tiket",
        y="Jumlah",
        color="Status",
        barmode="group",
        text="Jumlah",
        category_orders={"Kelas Tiket": order},
        color_discrete_map=SURVIVAL_COLOR_MAP,
    )
    fig.update_traces(textposition="outside")
    fig = _style_plotly(
        fig,
        "3. Keselamatan Penumpang Berdasarkan Kelas Tiket (Pclass)",
        "Kelas Tiket",
        "Jumlah Penumpang",
    )

    insight = (
        f"Terdapat gradien sosial-ekonomi yang jelas: tingkat keselamatan **Kelas 1 adalah {rates.get(1, 0):.2f}%**, "
        f"**Kelas 2 sebesar {rates.get(2, 0):.2f}%**, dan **Kelas 3 hanya {rates.get(3, 0):.2f}%**. "
        f"Penumpang kelas atas umumnya menempati dek yang lebih dekat dengan sekoci penyelamat."
    )
    return fig, insight


def plot_4_age_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """4. Distribusi umur penumpang."""
    age_clean = df["Age"].dropna()
    fig = px.histogram(
        df.dropna(subset=["Age"]),
        x="Age",
        nbins=30,
        marginal="box",
        color_discrete_sequence=[COLOR_BLUE],
    )
    fig = _style_plotly(
        fig,
        "4. Distribusi Usia Penumpang Titanic",
        "Usia (Tahun)",
        "Frekuensi Penumpang",
    )

    mean_age = age_clean.mean()
    median_age = age_clean.median()
    min_age = age_clean.min()
    max_age = age_clean.max()
    missing_age = int(df["Age"].isnull().sum())

    insight = (
        f"Usia penumpang tersebar dari **{min_age:.2f} tahun hingga {max_age:.1f} tahun**, dengan rata-rata "
        f"**{mean_age:.2f} tahun** dan median **{median_age:.1f} tahun**. Distribusi sedikit miring ke kanan "
        f"(*right-skewed*) dengan konsentrasi terbanyak pada dewasa muda (20–35 tahun). Terdapat **{missing_age} "
        f"nilai kosong** yang aman diimputasi menggunakan median pada data training."
    )
    return fig, insight


def plot_5_fare_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """5. Distribusi harga tiket (Fare)."""
    fare_clean = df["Fare"].dropna()
    fig = px.histogram(
        df.dropna(subset=["Fare"]),
        x="Fare",
        nbins=40,
        marginal="box",
        color_discrete_sequence=[COLOR_NAVY],
    )
    fig = _style_plotly(
        fig,
        "5. Distribusi Harga Tiket Penumpang (Fare)",
        "Harga Tiket (£)",
        "Frekuensi Penumpang",
    )

    insight = (
        f"Harga tiket sangat miring ke kanan (*highly right-skewed*): median hanya **£{fare_clean.median():.2f}**, "
        f"sedangkan rata-rata mencapai **£{fare_clean.mean():.2f}** akibat keberadaan outlier tiket mewah hingga "
        f"**£{fare_clean.max():.2f}**. Perbedaan skala yang lebar ini menjadi alasan perlunya fitur turunan "
        f"`FarePerPerson` dan *feature scaling* untuk algoritma berbasis jarak seperti SVM."
    )
    return fig, insight


def plot_6_survival_by_embarked(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """6. Survival berdasarkan Embarked."""
    eda_df = _prepare_eda_df(df)
    valid_df = eda_df[eda_df["Embarked"].notna()]
    grouped = valid_df.groupby(["Pelabuhan", "Status"]).size().reset_index(name="Jumlah")
    rates = valid_df.groupby("Embarked")["Survived"].mean() * 100

    fig = px.bar(
        grouped,
        x="Pelabuhan",
        y="Jumlah",
        color="Status",
        barmode="group",
        text="Jumlah",
        color_discrete_map=SURVIVAL_COLOR_MAP,
    )
    fig.update_traces(textposition="outside")
    fig = _style_plotly(
        fig,
        "6. Keselamatan Penumpang Berdasarkan Pelabuhan Keberangkatan (Embarked)",
        "Pelabuhan Keberangkatan",
        "Jumlah Penumpang",
    )

    insight = (
        f"Penumpang yang naik dari **Cherbourg (C)** memiliki tingkat keselamatan tertinggi sebesar "
        f"**{rates.get('C', 0):.2f}%**, diikuti **Queenstown (Q)** sebesar **{rates.get('Q', 0):.2f}%**, "
        f"dan **Southampton (S)** sebesar **{rates.get('S', 0):.2f}%** meskipun Southampton menyumbang jumlah "
        f"penumpang terbanyak. Perbedaan ini berkorelasi dengan proporsi penumpang Kelas 1 yang lebih tinggi di Cherbourg."
    )
    return fig, insight


def plot_7_survival_by_family_size(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """7. Survival berdasarkan jumlah keluarga (FamilySize = SibSp + Parch + 1)."""
    eda_df = _prepare_eda_df(df)
    fam_stats = (
        eda_df.groupby("FamilySize")
        .agg(Total=("Survived", "count"), SurvivalRate=("Survived", "mean"))
        .reset_index()
    )
    fam_stats["SurvivalRate (%)"] = (fam_stats["SurvivalRate"] * 100).round(2)

    fig = px.bar(
        fam_stats,
        x="FamilySize",
        y="SurvivalRate (%)",
        text="SurvivalRate (%)",
        hover_data=["Total"],
        color="SurvivalRate (%)",
        color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig = _style_plotly(
        fig,
        "7. Tingkat Keselamatan Berdasarkan Ukuran Keluarga (FamilySize)",
        "Jumlah Anggota Keluarga (SibSp + Parch + 1)",
        "Persentase Keselamatan (%)",
    )
    fig.update_xaxes(dtick=1)

    alone_rate = float(eda_df.loc[eda_df["FamilySize"] == 1, "Survived"].mean() * 100)
    small_fam_rate = float(eda_df.loc[eda_df["FamilySize"].between(2, 4), "Survived"].mean() * 100)
    large_fam_rate = float(eda_df.loc[eda_df["FamilySize"] >= 5, "Survived"].mean() * 100)

    insight = (
        f"Penumpang dalam **keluarga kecil (2–4 orang)** memiliki tingkat keselamatan tertinggi sebesar "
        f"**{small_fam_rate:.2f}%**, melampaui penumpang **sendirian (FamilySize = 1)** sebesar "
        f"**{alone_rate:.2f}%** maupun **keluarga besar (>= 5 orang)** yang turun tajam ke **{large_fam_rate:.2f}%**. "
        f"Temuan ini memvalidasi pembuatan fitur `FamilySize` dan `IsAlone`."
    )
    return fig, insight


def plot_8_age_vs_survival(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """8. Hubungan Age dengan Survival."""
    eda_df = _prepare_eda_df(df).dropna(subset=["Age"])
    fig = px.histogram(
        eda_df,
        x="Age",
        color="Status",
        nbins=30,
        barmode="overlay",
        opacity=0.65,
        marginal="violin",
        color_discrete_map=SURVIVAL_COLOR_MAP,
    )
    fig = _style_plotly(
        fig,
        "8. Hubungan Usia (Age) terhadap Status Keselamatan",
        "Usia (Tahun)",
        "Jumlah Penumpang",
    )

    child_rate = float(eda_df.loc[eda_df["Age"] <= 12, "Survived"].mean() * 100)
    adult_rate = float(eda_df.loc[eda_df["Age"] > 12, "Survived"].mean() * 100)
    med_surv = float(eda_df.loc[eda_df["Survived"] == 1, "Age"].median())
    med_not = float(eda_df.loc[eda_df["Survived"] == 0, "Age"].median())

    insight = (
        f"Kelompok **anak-anak (<= 12 tahun)** mencatat tingkat keselamatan **{child_rate:.2f}%**, jauh lebih "
        f"tinggi dibanding penumpang usia > 12 tahun sebesar **{adult_rate:.2f}%**. Median usia penumpang selamat "
        f"adalah **{med_surv:.1f} tahun** vs **{med_not:.1f} tahun** untuk yang tidak selamat."
    )
    return fig, insight


def plot_9_correlation_heatmap(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """9. Korelasi antarvariabel numerik menggunakan Heatmap."""
    num_df = df.copy()
    if "PassengerId" in num_df.columns:
        num_df = num_df.drop(columns=["PassengerId"])
    if {"SibSp", "Parch"}.issubset(num_df.columns):
        num_df["FamilySize"] = num_df["SibSp"].fillna(0) + num_df["Parch"].fillna(0) + 1
    if "Sex" in num_df.columns:
        num_df["Sex_Female"] = (num_df["Sex"].astype(str).str.lower() == "female").astype(int)

    corr = num_df.select_dtypes(include=[np.number]).corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    fig = _style_plotly(
        fig,
        "9. Matriks Korelasi Antarvariabel (Heatmap)",
        "Variabel",
        "Variabel",
    )

    surv_corr = corr["Survived"].drop("Survived") if "Survived" in corr.columns else pd.Series(dtype=float)
    top_pos = surv_corr.idxmax() if len(surv_corr) > 0 else "-"
    top_pos_val = surv_corr.max() if len(surv_corr) > 0 else 0.0
    top_neg = surv_corr.idxmin() if len(surv_corr) > 0 else "-"
    top_neg_val = surv_corr.min() if len(surv_corr) > 0 else 0.0

    insight = (
        f"Korelasi positif terkuat dengan `Survived` adalah **`{top_pos}` (r = {top_pos_val:+.2f})**, sedangkan "
        f"korelasi negatif terkuat adalah **`{top_neg}` (r = {top_neg_val:+.2f})** (semakin rendah angka kelas tiket "
        f"berarti kelas lebih tinggi). Korelasi tinggi antara `SibSp`, `Parch`, dan `FamilySize` bersifat wajar "
        f"karena `FamilySize` merupakan kombinasi keduanya. Catatan: korelasi menunjukkan asosiasi statistik, bukan sebab-akibat."
    )
    return fig, insight


def plot_10_numeric_hist_boxplot(df: pd.DataFrame) -> Tuple[plt.Figure, str]:
    """
    10. Analisis distribusi fitur numerik (Age, Fare, SibSp, Parch) menggunakan Histogram & Boxplot
    berbasis Matplotlib dan Seaborn.
    """
    numeric_cols = [c for c in ["Age", "Fare", "SibSp", "Parch"] if c in df.columns]
    n_cols = len(numeric_cols)

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(n_cols, 2, figsize=(12, 3.2 * n_cols))
    if n_cols == 1:
        axes = np.array([axes])

    skew_notes = []
    for idx, col in enumerate(numeric_cols):
        series = df[col].dropna()
        skew_val = series.skew()
        skew_notes.append(f"`{col}` (skew={skew_val:.2f})")

        # Histogram + KDE
        sns.histplot(series, kde=True, ax=axes[idx, 0], color=COLOR_BLUE, edgecolor="white")
        axes[idx, 0].set_title(f"Histogram & KDE: {col}", fontsize=11, fontweight="bold", color=COLOR_NAVY)
        axes[idx, 0].set_xlabel(col)
        axes[idx, 0].set_ylabel("Frekuensi")

        # Boxplot
        sns.boxplot(x=series, ax=axes[idx, 1], color=COLOR_LIGHT_BLUE, flierprops={"markerfacecolor": COLOR_NOT_SURVIVED, "markersize": 4})
        axes[idx, 1].set_title(f"Boxplot (Deteksi Outlier): {col}", fontsize=11, fontweight="bold", color=COLOR_NAVY)
        axes[idx, 1].set_xlabel(col)

    fig.suptitle(
        "10. Analisis Distribusi & Outlier Fitur Numerik (Histogram dan Boxplot)",
        fontsize=14,
        fontweight="bold",
        color=COLOR_NAVY,
        y=1.01,
    )
    plt.tight_layout()

    insight = (
        f"Nilai kemiringan (*skewness*) fitur numerik: {', '.join(skew_notes)}. "
        f"`Fare`, `SibSp`, dan `Parch` memiliki distribusi condong ke kanan (*positively skewed*) dengan sejumlah "
        f"outlier yang sah secara historis (tiket suite mahal dan keluarga besar). Oleh karena itu, imputasi "
        f"menggunakan **median** jauh lebih tahan (*robust*) terhadap outlier dibanding rata-rata (*mean*)."
    )
    return fig, insight
