"""
Titanic Survival Prediction - Exploratory Data Analysis & Machine Learning Web Application
Universitas Pamulang | Teknik Informatika

Jalankan secara lokal:
    streamlit run app.py
"""

from pathlib import Path
from typing import Dict, Any, Optional
import base64
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from src.data_loader import (
    DEFAULT_TRAIN_PATH,
    DEFAULT_TEST_PATH,
    fetch_public_titanic_csv,
    get_attribute_dictionary,
    get_dataset_summary,
    load_titanic_data,
)
from src.data_preprocessing import get_preprocessing_comparison
from src.eda import (
    plot_1_survival_distribution,
    plot_2_survival_by_sex,
    plot_3_survival_by_pclass,
    plot_4_age_distribution,
    plot_5_fare_distribution,
    plot_6_survival_by_embarked,
    plot_7_survival_by_family_size,
    plot_8_age_vs_survival,
    plot_9_correlation_heatmap,
    plot_10_numeric_hist_boxplot,
)
from src.evaluate_model import (
    METRIC_EXPLANATIONS,
    interpret_confusion_matrix,
    plot_accuracy_comparison,
    plot_confusion_matrix_plotly,
    plot_feature_importance,
    plot_metrics_comparison,
    plot_roc_curves,
)
from src.prediction import (
    build_single_passenger_dataframe,
    plot_prediction_probability,
    predict_batch_dataframe,
    predict_single_passenger,
    validate_batch_dataframe,
)
from src.train_model import (
    ALGORITHM_INFO,
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    METADATA_PATH,
    load_saved_best_model,
    load_saved_metadata,
    train_and_evaluate_all_models,
)

PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"


def get_page_icon():
    if LOGO_PATH.exists():
        try:
            return Image.open(LOGO_PATH)
        except Exception:
            return None
    return None


st.set_page_config(
    page_title="Titanic Survival Prediction | ML Analytics",
    page_icon=get_page_icon(),
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_logo_base64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("utf-8")


def inject_custom_css(dark_mode: bool = False) -> None:
    if dark_mode:
        bg_main = "#08121E"
        bg_surface = "#0F1E30"
        bg_elevated = "#15283E"
        bg_sidebar = "#060E18"
        text_primary = "#F1F5F9"
        text_secondary = "#94A3B8"
        border_subtle = "rgba(148, 163, 184, 0.16)"
        border_strong = "rgba(59, 130, 246, 0.35)"
        accent = "#3B82F6"
        accent_hover = "#2563EB"
        card_shadow = "0 4px 20px rgba(0, 0, 0, 0.28)"
        card_shadow_hover = "0 10px 28px rgba(0, 0, 0, 0.42)"
        pill_bg = "rgba(59, 130, 246, 0.14)"
        pill_text = "#93C5FD"
        table_bg = "#0F1E30"
    else:
        bg_main = "#F5F7FB"
        bg_surface = "#FFFFFF"
        bg_elevated = "#F8FAFC"
        bg_sidebar = "#0B1D30"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        border_subtle = "rgba(15, 23, 42, 0.08)"
        border_strong = "rgba(29, 78, 216, 0.22)"
        accent = "#1D4ED8"
        accent_hover = "#1E40AF"
        card_shadow = "0 2px 12px rgba(15, 23, 42, 0.05)"
        card_shadow_hover = "0 10px 26px rgba(15, 23, 42, 0.09)"
        pill_bg = "#EFF6FF"
        pill_text = "#1D4ED8"
        table_bg = "#FFFFFF"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            --bg-main: {bg_main};
            --bg-surface: {bg_surface};
            --bg-elevated: {bg_elevated};
            --bg-sidebar: {bg_sidebar};
            --text-primary: {text_primary};
            --text-secondary: {text_secondary};
            --border-subtle: {border_subtle};
            --border-strong: {border_strong};
            --accent: {accent};
            --accent-hover: {accent_hover};
            --shadow-sm: {card_shadow};
            --shadow-md: {card_shadow_hover};
            --pill-bg: {pill_bg};
            --pill-text: {pill_text};
        }}

        html, body, [class*="css"], .stApp {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
        }}

        .stApp {{
            background-color: var(--bg-main);
            color: var(--text-primary);
            transition: background-color 0.28s ease, color 0.28s ease;
        }}

        /* Main container spacing & smooth entrance */
        .main .block-container {{
            padding-top: 1.8rem;
            padding-bottom: 3rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
            max-width: 1360px;
            animation: pageFadeIn 0.35s cubic-bezier(0.16, 1, 0.3, 1);
        }}

        @keyframes pageFadeIn {{
            from {{
                opacity: 0;
                transform: translateY(6px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        /* Hide default footer clutter */
        footer {{
            visibility: hidden;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #091726 0%, #0E243B 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.4rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}

        .sidebar-brand {{
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            padding: 12px 10px 18px 10px;
            margin-bottom: 10px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.10);
        }}
        .sidebar-logo-wrap {{
            width: 88px;
            height: 88px;
            border-radius: 50%;
            padding: 5px;
            background: rgba(255, 255, 255, 0.96);
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35), 0 0 0 3px rgba(59, 130, 246, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 12px;
            transition: transform 0.25s ease;
        }}
        .sidebar-logo-wrap:hover {{
            transform: scale(1.04);
        }}
        .sidebar-logo-wrap img {{
            width: 100%;
            height: 100%;
            object-fit: contain;
            border-radius: 50%;
        }}
        .sidebar-brand-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #FFFFFF !important;
            letter-spacing: -0.01em;
            line-height: 1.25;
        }}
        .sidebar-brand-sub {{
            font-size: 0.74rem;
            font-weight: 500;
            color: #93C5FD !important;
            margin-top: 4px;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        /* Sleek sidebar navigation radio */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 4px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: transparent;
            padding: 9px 13px;
            border-radius: 9px;
            margin: 0;
            cursor: pointer;
            border: 1px solid transparent;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: rgba(59, 130, 246, 0.16);
            border-color: rgba(147, 197, 253, 0.18);
            transform: translateX(3px);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.34) 0%, rgba(37, 99, 235, 0.12) 100%);
            border-color: rgba(96, 165, 250, 0.45);
            box-shadow: inset 3px 0 0 #60A5FA;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}
        /* Hide radio circle indicator for clean web sidebar feel */
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
            display: none;
        }}

        .sidebar-footer {{
            margin-top: 18px;
            padding-top: 14px;
            border-top: 1px solid rgba(255, 255, 255, 0.10);
            font-size: 0.75rem;
            color: #94A3B8 !important;
            line-height: 1.5;
        }}

        /* Hero Banner */
        .hero-banner {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #091B2E 0%, #10325A 52%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 32px 36px;
            border-radius: 18px;
            margin-bottom: 24px;
            box-shadow: 0 14px 36px rgba(9, 27, 46, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }}
        .hero-banner::after {{
            content: "";
            position: absolute;
            top: -45%;
            right: -8%;
            width: 340px;
            height: 340px;
            background: radial-gradient(circle, rgba(96, 165, 250, 0.25) 0%, rgba(96, 165, 250, 0) 70%);
            pointer-events: none;
        }}
        .hero-eyebrow {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            color: #BFDBFE;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.16);
            padding: 5px 12px;
            border-radius: 999px;
            margin-bottom: 12px;
        }}
        .hero-banner h1 {{
            color: #FFFFFF !important;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            line-height: 1.18;
            margin: 0 0 10px 0;
        }}
        .hero-banner p {{
            color: #DBEAFE !important;
            font-size: 0.98rem;
            line-height: 1.6;
            max-width: 780px;
            margin: 0;
        }}

        /* Page Header (for inner pages) */
        .page-header {{
            margin-bottom: 22px;
            padding-bottom: 14px;
            border-bottom: 1px solid var(--border-subtle);
        }}
        .page-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--accent);
            margin-bottom: 4px;
        }}
        .page-title {{
            font-size: 1.65rem;
            font-weight: 800;
            color: var(--text-primary);
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.25;
        }}
        .page-subtitle {{
            font-size: 0.92rem;
            color: var(--text-secondary);
            margin-top: 6px;
            margin-bottom: 0;
            line-height: 1.5;
        }}

        /* Section heading */
        .section-heading {{
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.01em;
            margin: 18px 0 12px 0;
            padding-left: 11px;
            border-left: 3.5px solid var(--accent);
        }}

        /* KPI Metric Cards */
        .metric-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--accent);
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: var(--shadow-sm);
            margin-bottom: 14px;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-md);
            border-color: var(--border-strong);
        }}
        .metric-card .label {{
            font-size: 0.74rem;
            font-weight: 700;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .metric-card .value {{
            font-size: 1.72rem;
            font-weight: 800;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            margin-top: 6px;
            line-height: 1.15;
        }}
        .metric-card .sub {{
            font-size: 0.80rem;
            color: var(--text-secondary);
            margin-top: 5px;
        }}

        /* Insight / Callout Box */
        .insight-box {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-left: 4px solid var(--accent);
            border-radius: 12px;
            padding: 16px 20px;
            margin-top: 8px;
            margin-bottom: 20px;
            box-shadow: var(--shadow-sm);
            color: var(--text-primary);
            line-height: 1.6;
            font-size: 0.92rem;
        }}
        .insight-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--accent);
            margin-bottom: 5px;
        }}

        /* Prediction Result Cards */
        .result-card {{
            padding: 26px 24px;
            border-radius: 16px;
            text-align: center;
            color: #FFFFFF;
            margin-bottom: 16px;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
        }}
        .result-survived {{
            background: linear-gradient(135deg, #065F46 0%, #059669 55%, #10B981 100%);
        }}
        .result-not-survived {{
            background: linear-gradient(135deg, #7F1D1D 0%, #B91C1C 55%, #DC2626 100%);
        }}
        .result-badge {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.18);
            margin-bottom: 10px;
        }}
        .result-status {{
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.01em;
            margin: 0;
            color: #FFFFFF !important;
        }}
        .result-prob {{
            font-size: 1.02rem;
            margin-top: 8px;
            color: rgba(255, 255, 255, 0.92) !important;
        }}

        /* Team Profile Cards */
        .team-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 16px;
            margin-top: 10px;
            margin-bottom: 18px;
        }}
        .team-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 20px;
            display: flex;
            align-items: center;
            gap: 16px;
            box-shadow: var(--shadow-sm);
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }}
        .team-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-md);
            border-color: var(--border-strong);
        }}
        .team-avatar {{
            width: 52px;
            height: 52px;
            border-radius: 12px;
            background: linear-gradient(135deg, #0F2537 0%, #1D4ED8 100%);
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.05rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            letter-spacing: 0.03em;
        }}
        .team-name {{
            font-size: 1.0rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0 0 3px 0;
        }}
        .team-nim {{
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--accent);
            font-variant-numeric: tabular-nums;
            margin: 0 0 4px 0;
        }}
        .team-role {{
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin: 0;
        }}

        /* About Institution Banner */
        .institution-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 22px 24px;
            display: flex;
            align-items: center;
            gap: 20px;
            box-shadow: var(--shadow-sm);
            margin-bottom: 22px;
        }}
        .institution-card img {{
            width: 76px;
            height: 76px;
            object-fit: contain;
            flex-shrink: 0;
        }}

        /* Enhanced Streamlit Widgets */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 4px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            padding: 8px 16px;
            font-weight: 600;
            font-size: 0.88rem;
            color: var(--text-secondary);
            transition: all 0.2s ease;
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--accent) !important;
            background-color: var(--pill-bg);
        }}

        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.90rem !important;
            padding: 0.55rem 1.2rem !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }}
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 14px rgba(29, 78, 216, 0.26) !important;
        }}
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 7px 20px rgba(29, 78, 216, 0.36) !important;
        }}

        div[data-testid="stExpander"] {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            box-shadow: var(--shadow-sm);
            overflow: hidden;
        }}

        div[data-testid="stDataFrame"] {{
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border-subtle);
            background-color: {table_bg};
        }}

        /* Responsive adjustments */
        @media (max-width: 900px) {{
            .main .block-container {{
                padding-left: 1.1rem;
                padding-right: 1.1rem;
                padding-top: 1.2rem;
            }}
            .hero-banner {{
                padding: 24px 20px;
            }}
            .hero-banner h1 {{
                font-size: 1.55rem;
            }}
            .page-title {{
                font-size: 1.38rem;
            }}
            .metric-card .value {{
                font-size: 1.45rem;
            }}
        }}

        @media (max-width: 640px) {{
            .institution-card {{
                flex-direction: column;
                text-align: center;
                padding: 18px;
            }}
            .hero-banner h1 {{
                font-size: 1.35rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str = "") -> None:
    sub_html = f'<p class="page-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{kicker}</div>
            <h2 class="page-title">{title}</h2>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str) -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)


def render_metric_card(label: str, value: str, sub: str = "", accent_color: str = "#1D4ED8") -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-top-color: {accent_color};">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_box(title: str, content: str) -> None:
    st.markdown(
        f"""
        <div class="insight-box">
            <div class="insight-kicker">{title}</div>
            <div>{content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_load_dataset(path_str: str) -> pd.DataFrame:
    return load_titanic_data(Path(path_str))


@st.cache_data(show_spinner=False)
def cached_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    return get_dataset_summary(df)


@st.cache_data(show_spinner=False)
def cached_preprocessing_comparison(df: pd.DataFrame) -> Dict[str, Any]:
    return get_preprocessing_comparison(df)


@st.cache_resource(show_spinner=False)
def cached_load_best_model():
    return load_saved_best_model()


@st.cache_resource(show_spinner=False)
def cached_load_all_models():
    if ALL_MODELS_PATH.exists():
        return joblib.load(ALL_MODELS_PATH)
    return None


def ensure_dataset_ready() -> Optional[pd.DataFrame]:
    if DEFAULT_TRAIN_PATH.exists():
        return cached_load_dataset(str(DEFAULT_TRAIN_PATH))

    st.warning(
        "File dataset `data/train.csv` belum tersedia di direktori proyek. "
        "Unggah file `train.csv` dari Kaggle atau gunakan unduh otomatis di bawah ini."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Opsi 1: Unggah train.csv")
        uploaded = st.file_uploader("Pilih file train.csv", type=["csv"], key="init_train_upload")
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                if "Survived" not in df_up.columns:
                    st.error("Kolom target `Survived` tidak ditemukan. Pastikan file yang diunggah adalah `train.csv`.")
                else:
                    DEFAULT_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
                    df_up.to_csv(DEFAULT_TRAIN_PATH, index=False)
                    st.cache_data.clear()
                    st.success("Dataset `data/train.csv` berhasil disimpan. Memuat ulang aplikasi...")
                    st.rerun()
            except Exception as err:
                st.error(f"Gagal membaca file CSV: {err}")

    with col2:
        st.subheader("Opsi 2: Unduh Otomatis")
        st.write("Unduh dataset Titanic Kaggle (`train.csv`, 891 baris) langsung ke folder `data/train.csv`.")
        if st.button("Unduh Dataset Titanic", type="primary", use_container_width=True):
            try:
                with st.spinner("Mengunduh dataset Titanic..."):
                    fetch_public_titanic_csv(DEFAULT_TRAIN_PATH)
                st.cache_data.clear()
                st.success("Dataset berhasil diunduh.")
                st.rerun()
            except Exception as err:
                st.error(
                    f"Gagal mengunduh otomatis ({err}). Unduh manual dari "
                    "https://www.kaggle.com/competitions/titanic/data lalu unggah melalui Opsi 1."
                )
    return None


def ensure_model_ready(df: pd.DataFrame) -> bool:
    if BEST_MODEL_PATH.exists() and METADATA_PATH.exists():
        return True

    st.info(
        "Model tersimpan belum ditemukan di `models/best_model.joblib`. "
        "Menjalankan pelatihan awal untuk 4 algoritma klasifikasi dengan 5-Fold Stratified Cross-Validation..."
    )
    progress_bar = st.progress(0.0, text="Memulai pelatihan model...")
    try:
        train_and_evaluate_all_models(
            df=df,
            use_cv_tuning=False,
            save_artifacts=True,
            progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
        )
        cached_load_best_model.clear()
        cached_load_all_models.clear()
        st.success("Pelatihan awal selesai dan model terbaik telah disimpan ke `models/best_model.joblib`.")
        return True
    except Exception as err:
        st.error(f"Terjadi galat saat melatih model: {err}")
        return False


def page_home(df: pd.DataFrame, summary: Dict[str, Any], metadata: Optional[Dict[str, Any]]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Universitas Pamulang &bull; Machine Learning Web Application</div>
            <h1>Titanic Survival Prediction</h1>
            <p>
                Dashboard analitik eksploratif dan pemodelan klasifikasi untuk memprediksi peluang keselamatan
                penumpang RMS Titanic menggunakan Decision Tree, Random Forest, Support Vector Machine, dan Gaussian Naive Bayes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Penumpang", f"{summary['n_rows']:,}", f"{summary['n_cols']} kolom atribut", "#1D4ED8")
    with c2:
        render_metric_card("Penumpang Selamat", f"{summary['survived_count']:,}", "Kelas Target = 1", "#059669")
    with c3:
        render_metric_card("Tidak Selamat", f"{summary['not_survived_count']:,}", "Kelas Target = 0", "#DC2626")
    with c4:
        render_metric_card("Rasio Keselamatan", f"{summary['survival_rate']:.2f}%", f"Data duplikat: {summary['n_duplicates']}", "#0284C7")

    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        render_section_heading("Ringkasan Proyek")
        st.write(
            """
            Aplikasi ini menyajikan seluruh tahapan pengerjaan Machine Learning secara terstruktur, mulai dari
            *Data Understanding*, *Exploratory Data Analysis (EDA)*, *Data Cleaning & Preprocessing* di dalam
            `Pipeline` bebas *data leakage*, pelatihan dan komparasi empat algoritma klasifikasi, evaluasi
            performa multimetrik, hingga inferensi prediksi tunggal maupun massal berbasis file CSV.
            """
        )

        render_section_heading("Alur Metodologi")
        steps_df = pd.DataFrame([
            {"Tahap": "1. Data Understanding", "Ringkasan": "Analisis 891 baris x 12 kolom, tipe data, missing values, duplikasi, dan distribusi target."},
            {"Tahap": "2. Exploratory Data Analysis", "Ringkasan": "10 visualisasi interaktif untuk memetakan pola keselamatan berdasarkan demografi dan kelas tiket."},
            {"Tahap": "3. Preprocessing Pipeline", "Ringkasan": "Feature engineering (FamilySize, IsAlone, Title, Deck, FarePerPerson), imputasi, encoding, dan scaling."},
            {"Tahap": "4. Training 4 Algoritma", "Ringkasan": "Stratified Split 80:20 dan 5-Fold Cross-Validation untuk Decision Tree, Random Forest, SVM, dan Gaussian NB."},
            {"Tahap": "5. Evaluasi & Inferensi", "Ringkasan": "Komparasi Accuracy, Precision, Recall, F1, ROC-AUC, serialisasi Joblib, prediksi tunggal & batch CSV."},
        ])
        st.dataframe(steps_df, use_container_width=True, hide_index=True)

    with right_col:
        render_section_heading("Model Terbaik Aktif")
        if metadata:
            best_name = metadata["best_model_name"]
            best_eval = metadata["evaluations"][best_name]
            render_metric_card(
                "Model Terpilih (Joblib)",
                best_name,
                f"Terakhir dilatih: {metadata['trained_at']}",
                "#059669",
            )
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Accuracy (Test)", f"{best_eval['Accuracy']*100:.2f}%")
                st.metric("Precision", f"{best_eval['Precision']*100:.2f}%")
            with m2:
                st.metric("F1-Score", f"{best_eval['F1-Score']*100:.2f}%")
                roc_val = best_eval.get("ROC-AUC")
                st.metric("ROC-AUC", f"{roc_val:.4f}" if roc_val is not None and not pd.isna(roc_val) else "N/A")

            with st.expander("Alasan Pemilihan Model Terbaik"):
                st.write(metadata["best_model_explanation"])
        else:
            st.info("Model belum dilatih. Buka menu Machine Learning untuk memulai pelatihan.")

        fig_dist, _ = plot_1_survival_distribution(df)
        fig_dist.update_layout(height=290, title=dict(text="Distribusi Kelas Target", font=dict(size=14)))
        st.plotly_chart(fig_dist, use_container_width=True)


def page_dataset_exploration(df: pd.DataFrame, summary: Dict[str, Any]) -> None:
    render_page_header(
        "Data Understanding",
        "Dataset Exploration",
        "Inspeksi struktur dataset Titanic, statistik deskriptif, missing values, filter interaktif, dan kamus atribut.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Jumlah Baris", f"{summary['n_rows']:,}", "Total observasi")
    with c2:
        render_metric_card("Jumlah Kolom", f"{summary['n_cols']}", "11 atribut + 1 target")
    with c3:
        render_metric_card("Total Missing Cells", f"{summary['total_missing_cells']:,}", f"{len(summary['missing_df'])} kolom dengan nilai kosong", "#D97706")
    with c4:
        render_metric_card("Data Duplikat", f"{summary['n_duplicates']}", "Baris identik penuh", "#059669")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Preview & Filter",
        "Kolom & Missing Values",
        "Statistik Deskriptif",
        "Kamus Atribut",
    ])

    with tab1:
        render_section_heading("Filter Data Interaktif")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            pclass_opts = sorted(df["Pclass"].dropna().unique().tolist())
            sel_pclass = st.multiselect("Kelas Tiket (Pclass)", pclass_opts, default=pclass_opts)
        with f2:
            sex_opts = sorted(df["Sex"].dropna().unique().tolist())
            sel_sex = st.multiselect("Jenis Kelamin (Sex)", sex_opts, default=sex_opts)
        with f3:
            surv_opts = [0, 1]
            sel_surv = st.multiselect(
                "Status (Survived)",
                surv_opts,
                default=surv_opts,
                format_func=lambda v: "Selamat (1)" if v == 1 else "Tidak Selamat (0)",
            )
        with f4:
            max_age = float(df["Age"].max()) if df["Age"].notna().any() else 80.0
            age_range = st.slider("Rentang Usia (Age)", min_value=0.0, max_value=max_age, value=(0.0, max_age))
            include_na_age = st.checkbox("Sertakan baris dengan Age kosong", value=True)

        mask = (
            df["Pclass"].isin(sel_pclass)
            & df["Sex"].isin(sel_sex)
            & df["Survived"].isin(sel_surv)
        )
        if include_na_age:
            mask &= df["Age"].isna() | df["Age"].between(age_range[0], age_range[1])
        else:
            mask &= df["Age"].between(age_range[0], age_range[1])

        filtered_df = df[mask].copy()
        st.caption(f"Menampilkan {len(filtered_df):,} dari {len(df):,} baris data.")
        st.dataframe(filtered_df, use_container_width=True, height=380)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="Unduh Data Hasil Filter (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="titanic_filtered.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                label="Unduh Dataset Asli (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="titanic_train_original.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with st.expander("Lima Baris Data Teratas (df.head)"):
            st.dataframe(summary["head"], use_container_width=True)

    with tab2:
        render_section_heading("Metadata Kolom & Missing Values")
        st.dataframe(summary["column_info"], use_container_width=True, hide_index=True)

        col_m1, col_m2 = st.columns([1.2, 1], gap="large")
        with col_m1:
            render_section_heading("Persentase Missing Values")
            if not summary["missing_df"].empty:
                fig_miss = px.bar(
                    summary["missing_df"],
                    x="Nama Kolom",
                    y="Missing (%)",
                    text=summary["missing_df"]["Missing (%)"].apply(lambda v: f"{v:.2f}%"),
                    color="Missing (%)",
                    color_continuous_scale=["#60A5FA", "#F59E0B", "#DC2626"],
                )
                fig_miss.update_traces(textposition="outside")
                fig_miss.update_layout(
                    yaxis_title="Persentase Kosong (%)",
                    xaxis_title="Kolom",
                    coloraxis_showscale=False,
                    yaxis=dict(range=[0, max(summary["missing_df"]["Missing (%)"]) * 1.18]),
                    margin=dict(l=30, r=20, t=20, b=30),
                )
                st.plotly_chart(fig_miss, use_container_width=True)
            else:
                st.success("Tidak ditemukan missing values pada dataset.")

        with col_m2:
            render_section_heading("Distribusi Kelas Target")
            st.dataframe(summary["target_summary"], use_container_width=True, hide_index=True)
            render_insight_box(
                "Catatan Kualitas Data",
                "Kolom <strong>Cabin</strong> memiliki proporsi kosong tertinggi sehingga diekstrak menjadi fitur "
                "<strong>Deck</strong> (nilai kosong dipetakan ke <code>Unknown</code>). Kolom <strong>Age</strong> "
                "diimputasi dengan median dan <strong>Embarked</strong> dengan modus yang dipelajari hanya dari data training.",
            )

    with tab3:
        render_section_heading("Statistik Deskriptif Fitur Numerik")
        st.dataframe(summary["numeric_desc"], use_container_width=True)
        render_section_heading("Statistik Deskriptif Fitur Kategorikal")
        st.dataframe(summary["categorical_desc"], use_container_width=True)

    with tab4:
        render_section_heading("Kamus Atribut Dataset Titanic")
        st.dataframe(get_attribute_dictionary(), use_container_width=True, hide_index=True)


def page_eda(df: pd.DataFrame) -> None:
    render_page_header(
        "Visual Analytics",
        "Exploratory Data Analysis (EDA)",
        "Eksplorasi visual terhadap 10 faktor utama keselamatan penumpang menggunakan Plotly, Matplotlib, dan Seaborn.",
    )

    tab_a, tab_b, tab_c, tab_d = st.tabs([
        "Target, Gender & Kelas",
        "Distribusi Usia & Tarif",
        "Pelabuhan, Keluarga & Usia",
        "Korelasi & Outlier Numerik",
    ])

    with tab_a:
        fig1, ins1 = plot_1_survival_distribution(df)
        st.plotly_chart(fig1, use_container_width=True)
        render_insight_box("Interpretasi Grafik 1", ins1)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            fig2, ins2 = plot_2_survival_by_sex(df)
            st.plotly_chart(fig2, use_container_width=True)
            render_insight_box("Interpretasi Grafik 2", ins2)
        with c2:
            fig3, ins3 = plot_3_survival_by_pclass(df)
            st.plotly_chart(fig3, use_container_width=True)
            render_insight_box("Interpretasi Grafik 3", ins3)

    with tab_b:
        fig4, ins4 = plot_4_age_distribution(df)
        st.plotly_chart(fig4, use_container_width=True)
        render_insight_box("Interpretasi Grafik 4", ins4)

        fig5, ins5 = plot_5_fare_distribution(df)
        st.plotly_chart(fig5, use_container_width=True)
        render_insight_box("Interpretasi Grafik 5", ins5)

    with tab_c:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            fig6, ins6 = plot_6_survival_by_embarked(df)
            st.plotly_chart(fig6, use_container_width=True)
            render_insight_box("Interpretasi Grafik 6", ins6)
        with c2:
            fig7, ins7 = plot_7_survival_by_family_size(df)
            st.plotly_chart(fig7, use_container_width=True)
            render_insight_box("Interpretasi Grafik 7", ins7)

        fig8, ins8 = plot_8_age_vs_survival(df)
        st.plotly_chart(fig8, use_container_width=True)
        render_insight_box("Interpretasi Grafik 8", ins8)

    with tab_d:
        fig9, ins9 = plot_9_correlation_heatmap(df)
        st.plotly_chart(fig9, use_container_width=True)
        render_insight_box("Interpretasi Grafik 9", ins9)

        fig10, ins10 = plot_10_numeric_hist_boxplot(df)
        st.pyplot(fig10, use_container_width=True)
        render_insight_box("Interpretasi Grafik 10", ins10)


def page_preprocessing(df: pd.DataFrame) -> None:
    render_page_header(
        "Feature Engineering & Pipeline",
        "Data Cleaning & Preprocessing",
        "Transformasi data mentah menjadi matriks numerik bersih menggunakan Pipeline Scikit-Learn bebas data leakage.",
    )
    comp = cached_preprocessing_comparison(df)

    render_insight_box(
        "Prinsip Anti-Data Leakage",
        "Seluruh parameter imputasi (median <code>Age</code>, <code>Fare</code>, <code>FarePerPerson</code>; modus "
        "<code>Embarked</code>), kategori <code>OneHotEncoder</code>, dan <code>StandardScaler</code> dipelajari "
        "hanya dari data training (80%) melalui <code>Pipeline</code> dan <code>ColumnTransformer</code>. "
        "Kolom <code>PassengerId</code> dan target <code>Survived</code> tidak dimasukkan ke matriks fitur.",
    )

    with st.expander("Rincian Tahapan Cleaning, Feature Engineering, Encoding & Scaling", expanded=True):
        st.markdown(
            """
            1. **Penghapusan Duplikat & Pemisahan X/y:** Menghapus baris duplikat penuh, memisahkan `Survived` sebagai target `y`, dan mengeluarkan `PassengerId`.
            2. **Feature Engineering (`TitanicFeatureEngineer`):**
               - `FamilySize = SibSp + Parch + 1`
               - `IsAlone = 1` jika `FamilySize == 1`, selain itu `0`
               - `Title` diekstrak dari `Name` (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`)
               - `Deck` diambil dari huruf awal `Cabin` (`A`–`G`, `Other`, atau `Unknown` jika kosong)
               - `FarePerPerson = Fare / FamilySize`
            3. **Imputasi Missing Values (Di dalam Pipeline):**
               - Fitur numerik (`Age`, `Fare`, `FarePerPerson`) menggunakan `SimpleImputer(strategy="median")`
               - Fitur kategorikal (`Embarked`, `Sex`, `Title`, `Deck`) menggunakan `SimpleImputer(strategy="most_frequent")`
            4. **Seleksi Kolom:** `PassengerId`, `Name`, `Ticket`, dan `Cabin` mentah dibuang setelah fitur turunannya diekstrak.
            5. **Encoding & Scaling:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` untuk fitur kategorikal dan `StandardScaler()` untuk model sensitif skala (SVM & Gaussian Naive Bayes).
            """
        )

    render_section_heading("Parameter Imputasi dari Data Training (80%)")
    imp_cols = st.columns(len(comp["learned_imputations"]))
    for col_ui, (k, v) in zip(imp_cols, comp["learned_imputations"].items()):
        with col_ui:
            render_metric_card(k, str(v), "Diterapkan ke Train & Test", "#0284C7")

    render_section_heading("Perbandingan Sebelum vs Sesudah Preprocessing")
    st.dataframe(comp["comparison_table"], use_container_width=True, hide_index=True)

    t1, t2, t3 = st.tabs([
        "Data Mentah (Sebelum)",
        "Hasil Feature Engineering",
        "Matriks Akhir (Encoded & Scaled)",
    ])
    with t1:
        st.dataframe(comp["raw_head"], use_container_width=True)
    with t2:
        st.dataframe(comp["fe_head"], use_container_width=True)
    with t3:
        st.caption(
            f"Dimensi matriks fitur akhir — Train: {comp['train_shape']}, Test: {comp['test_shape']} "
            f"(Total {len(comp['feature_names'])} fitur numerik)."
        )
        st.dataframe(comp["processed_train_head"], use_container_width=True)
        st.download_button(
            label="Unduh Contoh Data Hasil Preprocessing (CSV)",
            data=comp["processed_train_head"].to_csv(index=False).encode("utf-8"),
            file_name="titanic_preprocessed_sample.csv",
            mime="text/csv",
        )


def page_machine_learning(df: pd.DataFrame, metadata: Optional[Dict[str, Any]]) -> None:
    render_page_header(
        "Model Training & Tuning",
        "Machine Learning Modeling",
        "Konfigurasi pembagian data 80:20, tinjauan empat algoritma klasifikasi, dan pelatihan model terintegrasi Pipeline.",
    )

    render_section_heading("1. Pembagian Data Training dan Testing")
    c1, c2, c3, c4 = st.columns(4)
    n_total = len(df.drop_duplicates())
    n_train = int(round(n_total * 0.80))
    n_test = n_total - n_train
    with c1:
        render_metric_card("Data Training", f"{n_train} baris", "Proporsi 80%", "#1D4ED8")
    with c2:
        render_metric_card("Data Testing", f"{n_test} baris", "Proporsi 20%", "#059669")
    with c3:
        render_metric_card("Random State", "42", "Reproducible split", "#0F172A")
    with c4:
        render_metric_card("Stratify = y", "Aktif", "Distribusi kelas seimbang", "#0284C7")

    render_insight_box(
        "Tujuan Train-Test Split",
        "Pembagian 80% data training dan 20% data testing memastikan evaluasi dilakukan pada data yang benar-benar "
        "belum pernah dilihat saat proses belajar. Pengaturan <code>stratify=y</code> menjaga proporsi kelas "
        "Selamat dan Tidak Selamat tetap konsisten di kedua subset, sedangkan <code>random_state=42</code> menjamin "
        "eksperimen dapat diulang dengan hasil identik.",
    )

    render_section_heading("2. Empat Algoritma Klasifikasi")
    algo_tabs = st.tabs(list(ALGORITHM_INFO.keys()))
    for tab, (name, info) in zip(algo_tabs, ALGORITHM_INFO.items()):
        with tab:
            st.markdown(f"**Konsep:** {info['konsep']}")
            st.markdown(f"**Cara Kerja:** {info['cara_kerja']}")
            col_p, col_k = st.columns(2)
            with col_p:
                st.success(f"**Kelebihan:** {info['kelebihan']}")
            with col_k:
                st.warning(f"**Kekurangan:** {info['kekurangan']}")
            st.info(f"**Alasan Pemilihan:** {info['alasan']}")

    render_section_heading("3. Konfigurasi & Eksekusi Pelatihan")
    mode = st.radio(
        "Pilih Mode Pelatihan:",
        [
            "Otomatis dengan Hyperparameter Tuning (5-Fold Stratified Cross-Validation)",
            "Manual (Atur Parameter Sendiri)",
        ],
        index=0,
    )
    use_cv = mode.startswith("Otomatis")

    custom_params: Dict[str, Any] = {}
    if not use_cv:
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Decision Tree**")
            custom_params["dt_criterion"] = st.selectbox("Criterion (DT)", ["entropy", "gini"], index=0)
            custom_params["dt_max_depth"] = st.slider("Max Depth (DT)", 2, 15, 5)
            custom_params["dt_min_samples_split"] = st.slider("Min Samples Split (DT)", 2, 20, 6)

            st.markdown("**Support Vector Machine (SVM)**")
            custom_params["svm_kernel"] = st.selectbox("Kernel (SVM)", ["rbf", "linear"], index=0)
            custom_params["svm_c"] = st.select_slider("Regularisasi C (SVM)", options=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], value=1.0)
        with p2:
            st.markdown("**Random Forest**")
            custom_params["rf_n_estimators"] = st.slider("Jumlah Pohon / n_estimators (RF)", 50, 300, 150, step=25)
            custom_params["rf_max_depth"] = st.slider("Max Depth (RF)", 3, 20, 7)
            custom_params["rf_min_samples_split"] = st.slider("Min Samples Split (RF)", 2, 15, 4)

            st.markdown("**Gaussian Naive Bayes**")
            custom_params["nb_var_smoothing"] = st.select_slider(
                "var_smoothing (GNB)",
                options=[1e-9, 1e-8, 1e-7, 1e-5, 1e-3, 1e-1],
                value=1e-8,
            )

    if st.button("Latih dan Bandingkan 4 Model", type="primary", use_container_width=True):
        progress_bar = st.progress(0.0, text="Menyiapkan pipeline training...")
        try:
            result = train_and_evaluate_all_models(
                df=df,
                use_cv_tuning=use_cv,
                custom_params=custom_params if not use_cv else None,
                save_artifacts=True,
                progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
            )
            cached_load_best_model.clear()
            cached_load_all_models.clear()
            st.success(
                f"Pelatihan selesai. Model terbaik terpilih secara objektif: {result['best_model_name']} "
                "dan telah disimpan ke models/best_model.joblib."
            )
            st.dataframe(result["comparison_df"], use_container_width=True, hide_index=True)
            metadata = result["metadata"]
        except Exception as err:
            st.error(f"Gagal melatih model: {err}")

    if metadata:
        render_section_heading("4. Ringkasan Hasil Training Tersimpan")
        comp_df = pd.DataFrame(metadata["comparison"])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        c_meta1, c_meta2 = st.columns(2)
        with c_meta1:
            with st.expander("Parameter Terbaik Setiap Algoritma"):
                st.json(metadata["best_params"])
        with c_meta2:
            with st.expander("Metadata Versi Library & Penyimpanan Model"):
                st.json({
                    "trained_at": metadata["trained_at"],
                    "best_model_file": str(BEST_MODEL_PATH.name),
                    "library_versions": metadata["library_versions"],
                    "split_info": metadata["split_info"],
                })


def page_model_evaluation(metadata: Optional[Dict[str, Any]]) -> None:
    render_page_header(
        "Performance Benchmark",
        "Model Evaluation & Comparison",
        "Evaluasi menyeluruh empat algoritma pada data testing (20%) menggunakan metrik klasifikasi standar.",
    )

    if not metadata:
        st.warning("Hasil evaluasi belum tersedia. Jalankan pelatihan terlebih dahulu di menu Machine Learning.")
        return

    eval_results = metadata["evaluations"]
    df_comp = pd.DataFrame(metadata["comparison"])
    best_name = metadata["best_model_name"]

    st.success(f"Model Terbaik Berdasarkan Evaluasi Menyeluruh: {best_name}")
    render_insight_box("Kesimpulan Seleksi Model", metadata["best_model_explanation"])

    render_section_heading("1. Tabel Perbandingan Performa Model")
    st.dataframe(
        df_comp.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Skor Komposit"],
            color="#DBEAFE",
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        label="Unduh Tabel Evaluasi Model (CSV)",
        data=df_comp.to_csv(index=False).encode("utf-8"),
        file_name="titanic_model_evaluation.csv",
        mime="text/csv",
    )

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.plotly_chart(plot_accuracy_comparison(df_comp), use_container_width=True)
    with g2:
        st.plotly_chart(plot_metrics_comparison(df_comp), use_container_width=True)

    render_section_heading("2. Kurva ROC & ROC-AUC")
    st.plotly_chart(plot_roc_curves(eval_results), use_container_width=True)

    render_section_heading("3. Confusion Matrix & Classification Report")
    selected_algo = st.selectbox(
        "Pilih Algoritma:",
        options=df_comp["Algoritma"].tolist(),
        index=0,
    )
    sel_res = eval_results[selected_algo]
    cm_col, interp_col = st.columns([1.1, 1], gap="large")

    with cm_col:
        st.plotly_chart(
            plot_confusion_matrix_plotly(sel_res["confusion_matrix"], selected_algo),
            use_container_width=True,
        )
    with interp_col:
        st.markdown(f"#### Interpretasi Confusion Matrix — {selected_algo}")
        cm_interp = interpret_confusion_matrix(sel_res)
        for label, desc in cm_interp.items():
            st.markdown(f"- **{label}:** {desc}")

    st.markdown(f"#### Classification Report — {selected_algo}")
    cr_dict = metadata["classification_reports"][selected_algo]
    cr_df = pd.DataFrame.from_dict(cr_dict, orient="index").round(4)
    st.dataframe(cr_df, use_container_width=True)

    with st.expander("Penjelasan Metrik Evaluasi Klasifikasi"):
        for metric_name, explanation in METRIC_EXPLANATIONS.items():
            st.markdown(f"- **{metric_name}:** {explanation}")


def page_feature_importance(metadata: Optional[Dict[str, Any]]) -> None:
    render_page_header(
        "Model Interpretability",
        "Feature Importance",
        "Analisis kontribusi relatif setiap fitur terhadap keputusan klasifikasi pada model berbasis pohon.",
    )

    if not metadata or not metadata.get("feature_importances"):
        st.warning("Data Feature Importance belum tersedia. Jalankan pelatihan di menu Machine Learning.")
        return

    fi_map = metadata["feature_importances"]
    available_models = list(fi_map.keys())
    default_idx = available_models.index("Random Forest") if "Random Forest" in available_models else 0

    col_sel1, col_sel2 = st.columns([1.5, 1])
    with col_sel1:
        chosen_model = st.selectbox(
            "Model Berbasis Pohon (Tree-Based):",
            options=available_models,
            index=default_idx,
        )
    with col_sel2:
        top_n = st.slider("Jumlah Fitur Teratas", min_value=5, max_value=20, value=12)

    fi_df = pd.DataFrame(fi_map[chosen_model])
    st.plotly_chart(plot_feature_importance(fi_df, chosen_model, top_n=top_n), use_container_width=True)

    col_tbl, col_exp = st.columns([1.2, 1], gap="large")
    with col_tbl:
        render_section_heading("Tabel Peringkat Fitur")
        st.dataframe(fi_df, use_container_width=True, hide_index=True)
    with col_exp:
        render_section_heading("Ringkasan Faktor Dominan")
        top3 = fi_df.head(3)
        bullets = "\n".join(
            [f"- **#{int(r['Ranking'])} `{r['Fitur']}`** — kontribusi **{r['Persentase (%)']:.2f}%**." for _, r in top3.iterrows()]
        )
        st.markdown(f"Tiga fitur dengan bobot kontribusi tertinggi pada model **{chosen_model}**:\n{bullets}")

        render_insight_box(
            "Catatan Metodologis",
            "Nilai <em>Feature Importance</em> mengukur seberapa besar suatu fitur membantu menurunkan "
            "ketidakmurnian (<em>impurity</em>) saat pembentukan pohon keputusan. Nilai ini menggambarkan asosiasi "
            "statistik dalam data historis dan bukan pembuktian hubungan sebab-akibat langsung.",
        )


def page_survival_prediction(metadata: Optional[Dict[str, Any]]) -> None:
    render_page_header(
        "Single Inference",
        "Survival Prediction",
        "Simulasi prediksi keselamatan penumpang berdasarkan profil demografis dan tiket menggunakan model terbaik.",
    )

    pipeline = cached_load_best_model()
    if pipeline is None:
        st.error("Model terbaik (`models/best_model.joblib`) belum tersedia. Latih model di menu Machine Learning.")
        return

    active_name = metadata["best_model_name"] if metadata else "Model Terbaik Tersimpan"
    st.caption(f"Model aktif: {active_name} (models/best_model.joblib)")

    with st.form("single_prediction_form"):
        render_section_heading("Input Profil Penumpang")
        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            pclass = st.selectbox(
                "Passenger Class (Pclass)",
                options=[1, 2, 3],
                index=0,
                format_func=lambda v: {1: "1 — Kelas 1 (Atas)", 2: "2 — Kelas 2 (Menengah)", 3: "3 — Kelas 3 (Bawah)"}[v],
            )
            sex = st.selectbox(
                "Jenis Kelamin (Sex)",
                options=["female", "male"],
                format_func=lambda v: "Perempuan (female)" if v == "female" else "Laki-laki (male)",
            )
            title = st.selectbox(
                "Gelar Sosial (Title)",
                options=["Mrs", "Miss", "Mr", "Master", "Rare"],
                index=0,
                help="Gelar yang diekstrak dari kolom Name saat pelatihan model.",
            )

        with c2:
            age = st.number_input("Usia / Age (Tahun)", min_value=0.1, max_value=90.0, value=28.0, step=0.5)
            sibsp = st.number_input("Jumlah Saudara / Pasangan (SibSp)", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("Jumlah Orang Tua / Anak (Parch)", min_value=0, max_value=10, value=0, step=1)

        with c3:
            fare = st.number_input("Harga Tiket / Fare (£)", min_value=0.0, max_value=600.0, value=50.0, step=1.0)
            embarked = st.selectbox(
                "Pelabuhan Keberangkatan (Embarked)",
                options=["C", "Q", "S"],
                index=0,
                format_func=lambda v: {"C": "C — Cherbourg", "Q": "Q — Queenstown", "S": "S — Southampton"}[v],
            )
            deck = st.selectbox(
                "Dek Kabin (Deck)",
                options=["Unknown", "A", "B", "C", "D", "E", "F", "G"],
                index=0,
                help="Pilih Unknown jika lokasi kabin tidak diketahui.",
            )

        submitted = st.form_submit_button("Predict Keselamatan Penumpang", type="primary", use_container_width=True)

    if submitted:
        if sex == "male" and title in {"Mrs", "Miss"}:
            st.warning("Kombinasi input tidak lazim: jenis kelamin male dengan gelar Mrs/Miss. Prediksi tetap diproses sesuai input.")
        elif sex == "female" and title in {"Mr", "Master"}:
            st.warning("Kombinasi input tidak lazim: jenis kelamin female dengan gelar Mr/Master. Prediksi tetap diproses sesuai input.")

        passenger_df = build_single_passenger_dataframe(
            pclass=pclass,
            sex=sex,
            age=age,
            sibsp=sibsp,
            parch=parch,
            fare=fare,
            embarked=embarked,
            title=title,
            deck=deck,
        )

        res = predict_single_passenger(pipeline, passenger_df)

        st.markdown("---")
        r1, r2 = st.columns([1, 1.3], gap="large")
        with r1:
            if res["prediction"] == 1:
                prob_text = f"Probabilitas Selamat: <strong>{res['prob_survived']:.2f}%</strong>" if res["prob_survived"] is not None else ""
                st.markdown(
                    f"""
                    <div class="result-card result-survived">
                        <div class="result-badge">Hasil Klasifikasi</div>
                        <div class="result-status">SELAMAT</div>
                        <div class="result-prob">{prob_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                prob_text = f"Probabilitas Tidak Selamat: <strong>{res['prob_not_survived']:.2f}%</strong>" if res["prob_not_survived"] is not None else ""
                st.markdown(
                    f"""
                    <div class="result-card result-not-survived">
                        <div class="result-badge">Hasil Klasifikasi</div>
                        <div class="result-status">TIDAK SELAMAT</div>
                        <div class="result-prob">{prob_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            render_section_heading("Fitur Turunan Pipeline")
            derived_df = pd.DataFrame(
                [{"Fitur Rekayasa": k, "Nilai": str(v)} for k, v in res["derived_features"].items()]
            )
            st.dataframe(derived_df, use_container_width=True, hide_index=True)

        with r2:
            if res["prob_survived"] is not None and res["prob_not_survived"] is not None:
                st.plotly_chart(
                    plot_prediction_probability(res["prob_not_survived"], res["prob_survived"]),
                    use_container_width=True,
                )

            render_section_heading("Interpretasi Profil Penumpang")
            if res["confidence_note"]:
                st.write(res["confidence_note"])
            for f_text in res["factors"]:
                st.markdown(f"- {f_text}")


def page_batch_prediction(metadata: Optional[Dict[str, Any]]) -> None:
    render_page_header(
        "Batch Inference",
        "Batch Prediction (CSV)",
        "Unggah dataset penumpang berformat CSV untuk menjalankan prediksi massal dan mengunduh hasilnya.",
    )

    pipeline = cached_load_best_model()
    if pipeline is None:
        st.error("Model terbaik (`models/best_model.joblib`) belum tersedia. Latih model di menu Machine Learning.")
        return

    with st.expander("Format Kolom CSV & Template Contoh"):
        st.markdown(
            """
            - **Kolom Wajib:** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
            - **Kolom Opsional:** `Name` (untuk ekstraksi `Title`), `Cabin` (untuk ekstraksi `Deck`), `PassengerId`
            - Nilai kosong pada `Age`, `Fare`, `Embarked`, atau `Cabin` akan ditangani otomatis oleh *Pipeline* model.
            """
        )
        template_df = pd.DataFrame([
            {"PassengerId": 892, "Pclass": 3, "Name": "Kelly, Mr. James", "Sex": "male", "Age": 34.5, "SibSp": 0, "Parch": 0, "Ticket": "330911", "Fare": 7.8292, "Cabin": "", "Embarked": "Q"},
            {"PassengerId": 893, "Pclass": 1, "Name": "Snyder, Mrs. John Pillsbury", "Sex": "female", "Age": 23.0, "SibSp": 1, "Parch": 0, "Ticket": "21228", "Fare": 82.2667, "Cabin": "B45", "Embarked": "S"},
        ])
        st.download_button(
            label="Unduh Template CSV",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_titanic_batch.csv",
            mime="text/csv",
        )

    uploaded_batch = st.file_uploader("Unggah file CSV penumpang:", type=["csv"], key="batch_csv_uploader")

    use_local_test = False
    if uploaded_batch is None and DEFAULT_TEST_PATH.exists():
        use_local_test = st.checkbox(
            f"Gunakan file lokal data/{DEFAULT_TEST_PATH.name} untuk pengujian",
            value=False,
        )

    batch_df = None
    if uploaded_batch is not None:
        try:
            batch_df = pd.read_csv(uploaded_batch)
        except Exception as err:
            st.error(f"File CSV tidak valid atau gagal dibaca: {err}")
            return
    elif use_local_test:
        batch_df = pd.read_csv(DEFAULT_TEST_PATH)

    if batch_df is not None:
        render_section_heading("1. Preview Data Masukan")
        st.caption(f"Dimensi data: {batch_df.shape[0]:,} baris x {batch_df.shape[1]} kolom")
        st.dataframe(batch_df.head(10), use_container_width=True)

        is_valid, missing_cols, warnings = validate_batch_dataframe(batch_df)
        if not is_valid:
            st.error(f"Validasi kolom gagal. Kolom wajib berikut tidak ditemukan: {', '.join(missing_cols)}")
            return

        for w in warnings:
            st.warning(w)

        if st.button("Jalankan Batch Prediction", type="primary", use_container_width=True):
            try:
                with st.spinner("Memproses preprocessing dan prediksi massal..."):
                    result_df, summary = predict_batch_dataframe(pipeline, batch_df)

                st.success("Batch Prediction berhasil dijalankan.")
                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    render_metric_card("Total Diprediksi", f"{summary['total']:,}", "Penumpang")
                with b2:
                    render_metric_card("Diprediksi Selamat", f"{summary['predicted_survived']:,}", "Status SELAMAT", "#059669")
                with b3:
                    render_metric_card("Tidak Selamat", f"{summary['predicted_not_survived']:,}", "Status TIDAK SELAMAT", "#DC2626")
                with b4:
                    render_metric_card("Rasio Selamat", f"{summary['survival_rate']:.2f}%", "Hasil batch", "#0284C7")

                render_section_heading("2. Hasil Prediksi")
                st.dataframe(result_df, use_container_width=True, height=400)

                col_d1, col_d2 = st.columns(2)
                with col_d1:
                    st.download_button(
                        label="Unduh Hasil Prediksi Lengkap (CSV)",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="titanic_batch_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with col_d2:
                    if "PassengerId" in result_df.columns:
                        kaggle_sub = result_df[["PassengerId", "Predicted_Survived"]].rename(
                            columns={"Predicted_Survived": "Survived"}
                        )
                        st.download_button(
                            label="Unduh Format Submission Kaggle (CSV)",
                            data=kaggle_sub.to_csv(index=False).encode("utf-8"),
                            file_name="titanic_kaggle_submission.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
            except Exception as err:
                st.error(f"Terjadi galat saat menjalankan prediksi massal: {err}")


def page_about() -> None:
    render_page_header(
        "Project Information",
        "About Project",
        "Informasi latar belakang, metodologi, teknologi, referensi, serta tim pengembang proyek.",
    )

    logo_b64 = get_logo_base64(str(LOGO_PATH))
    if logo_b64:
        st.markdown(
            f"""
            <div class="institution-card">
                <img src="data:image/png;base64,{logo_b64}" alt="Logo Universitas Pamulang" />
                <div>
                    <div class="page-kicker" style="margin-bottom:2px;">Universitas Pamulang</div>
                    <div style="font-size:1.18rem; font-weight:800; line-height:1.3;">
                        Titanic Survival Prediction &mdash; Exploratory Data Analysis &amp; Machine Learning Web App
                    </div>
                    <div style="font-size:0.88rem; opacity:0.78; margin-top:4px;">
                        Tugas Proyek Mata Kuliah Machine Learning &bull; Program Studi Teknik Informatika
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_heading("Tim Pengembang")
    st.markdown(
        """
        <div class="team-grid">
            <div class="team-card">
                <div class="team-avatar">AR</div>
                <div>
                    <div class="team-name">Adriansyah Rivaldi</div>
                    <div class="team-nim">NIM: 241011401550</div>
                    <div class="team-role">Universitas Pamulang &bull; Teknik Informatika</div>
                </div>
            </div>
            <div class="team-card">
                <div class="team-avatar">LP</div>
                <div>
                    <div class="team-name">Luis Figo Prabowo</div>
                    <div class="team-nim">NIM: 241011400860</div>
                    <div class="team-role">Universitas Pamulang &bull; Teknik Informatika</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        render_section_heading("Latar Belakang & Tujuan")
        st.write(
            """
            Tragedi tenggelamnya kapal RMS Titanic pada 15 April 1912 menjadi salah satu studi kasus klasik dalam
            bidang Machine Learning dan Data Science untuk mempelajari bagaimana variabel demografis, kelas sosial,
            serta struktur keluarga berkaitan dengan peluang keselamatan penumpang.

            **Tujuan Proyek:**
            1. Melakukan *Data Understanding* dan *Exploratory Data Analysis (EDA)* secara menyeluruh.
            2. Menerapkan *Data Cleaning*, *Feature Engineering*, dan *Pipeline Preprocessing* yang bebas *data leakage*.
            3. Melatih dan membandingkan performa empat algoritma klasifikasi: Decision Tree, Random Forest, SVM, dan Gaussian Naive Bayes.
            4. Menyajikan aplikasi web interaktif berbasis Streamlit untuk prediksi keselamatan penumpang secara tunggal maupun massal.
            """
        )

        render_section_heading("Teknologi yang Digunakan")
        tech_df = pd.DataFrame([
            {"Kategori": "Bahasa & Web Framework", "Teknologi": "Python 3, Streamlit"},
            {"Kategori": "Pengolahan Data", "Teknologi": "Pandas, NumPy"},
            {"Kategori": "Machine Learning", "Teknologi": "Scikit-Learn (Pipeline, ColumnTransformer, GridSearchCV), Joblib"},
            {"Kategori": "Visualisasi Data", "Teknologi": "Plotly, Matplotlib, Seaborn"},
            {"Kategori": "Hosting & Deployment", "Teknologi": "GitHub & Streamlit Community Cloud"},
        ])
        st.dataframe(tech_df, use_container_width=True, hide_index=True)

    with c2:
        render_section_heading("Metodologi & Referensi")
        st.markdown(
            """
            - **Dataset:** Kaggle — *Titanic: Machine Learning from Disaster* (`https://www.kaggle.com/competitions/titanic/data`).
            - **Buku Acuan:** Abu Tholib, M.Kom (2023). *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit* (Bab 3–Bab 7). Pustaka Nurja, Universitas Nurul Jadid.
            - **Algoritma:** Decision Tree Classifier, Random Forest Classifier, Support Vector Machine (SVM), dan Gaussian Naive Bayes.
            - **Evaluasi:** Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, dan Classification Report pada 20% data uji (*stratified split*).
            """
        )


def main() -> None:
    logo_b64 = get_logo_base64(str(LOGO_PATH))

    with st.sidebar:
        logo_html = (
            f'<div class="sidebar-logo-wrap"><img src="data:image/png;base64,{logo_b64}" alt="Logo UNPAM" /></div>'
            if logo_b64
            else ""
        )
        st.markdown(
            f"""
            <div class="sidebar-brand">
                {logo_html}
                <div class="sidebar-brand-title">Titanic Survival ML</div>
                <div class="sidebar-brand-sub">Universitas Pamulang</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dark_mode = st.toggle("Mode Gelap", value=False)

        menu = st.radio(
            "Navigasi",
            options=[
                "Home / Dashboard",
                "Dataset Exploration",
                "Exploratory Data Analysis",
                "Data Preprocessing",
                "Machine Learning",
                "Model Evaluation",
                "Feature Importance",
                "Survival Prediction",
                "Batch Prediction",
                "About Project",
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown(
            """
            <div class="sidebar-footer">
                <strong>Machine Learning Project</strong><br/>
                Adriansyah Rivaldi<br/>
                Luis Figo Prabowo
            </div>
            """,
            unsafe_allow_html=True,
        )

    inject_custom_css(dark_mode=dark_mode)

    if menu == "About Project":
        page_about()
        return

    df = ensure_dataset_ready()
    if df is None:
        return

    summary = cached_dataset_summary(df)

    if menu in {
        "Home / Dashboard",
        "Model Evaluation",
        "Feature Importance",
        "Survival Prediction",
        "Batch Prediction",
    }:
        ensure_model_ready(df)

    metadata = load_saved_metadata()

    if menu == "Home / Dashboard":
        page_home(df, summary, metadata)
    elif menu == "Dataset Exploration":
        page_dataset_exploration(df, summary)
    elif menu == "Exploratory Data Analysis":
        page_eda(df)
    elif menu == "Data Preprocessing":
        page_preprocessing(df)
    elif menu == "Machine Learning":
        page_machine_learning(df, metadata)
    elif menu == "Model Evaluation":
        page_model_evaluation(metadata)
    elif menu == "Feature Importance":
        page_feature_importance(metadata)
    elif menu == "Survival Prediction":
        page_survival_prediction(metadata)
    elif menu == "Batch Prediction":
        page_batch_prediction(metadata)


if __name__ == "__main__":
    main()
