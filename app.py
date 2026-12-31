import json
import textwrap
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from langdetect import DetectorFactory, detect_langs
from lingua import Language, LanguageDetectorBuilder

DetectorFactory.seed = 0

# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "models" / "best_model.joblib"
METADATA_FILE = BASE_DIR / "models" / "metadata.json"
METRICS_FILE = BASE_DIR / "results" / "model_metrics.csv"

CONFUSION_MATRIX_FILES = {
    "Naive Bayes": BASE_DIR / "results" / "naive_bayes_confusion_matrix.csv",
    "Random Forest": BASE_DIR / "results" / "random_forest_confusion_matrix.csv",
    "Support Vector Machine": BASE_DIR / "results" / "support_vector_machine_confusion_matrix.csv",
}


# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="FakeNews Detection Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM DESIGN — DUSTY BLUE + SOFT CREAM
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --cream: #F3F1EB;
        --white: #FFFFFF;
        --blue: #456B89;
        --blue-dark: #20384B;
        --blue-soft: #AFC5D5;
        --blue-pale: #E8EFF4;
        --muted: #687987;
        --border: #DCE3E7;
    }

    .stApp { background: var(--cream); color: var(--blue-dark); }
    [data-testid="stHeader"] { background: rgba(243,241,235,.96); }
    [data-testid="stSidebar"] { display: none; }
    [data-testid="stHeaderActionElements"] { display: none !important; }
    footer { visibility: hidden; }

    .block-container {
        max-width: 1320px !important;
        padding-top: 3rem !important;
        padding-bottom: 3rem !important;
        overflow: visible !important;
    }

    section[data-testid="stMain"] > div {
        padding-top: 1rem !important;
        overflow: visible !important;
    }

    div[data-testid="stMarkdownContainer"] { overflow: visible !important; }

    h1, h2, h3, h4 { color: var(--blue-dark); letter-spacing: -.035em; }
    p, label, .stMarkdown { color: var(--blue-dark); }
    hr { border-color: #DCE3E7; }

    /* Brand */
    .top-brand {
        display: flex !important;
        align-items: center !important;
        gap: 12px;
        min-height: 75px !important;
        height: auto !important;
        padding: 8px 0 !important;
        overflow: visible !important;
        position: relative;
        z-index: 2;
    }

    .brand-mark {
        width: 52px !important;
        height: 52px !important;
        min-width: 52px !important;
        border-radius: 14px;
        background: linear-gradient(145deg, #557D9B, #294B67);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px !important;
        box-shadow: 0 5px 13px rgba(41,75,103,.2);
    }

    .brand-name {
        display: block !important;
        color: #20384B !important;
        font-size: 28px !important;
        font-weight: 800;
        letter-spacing: -0.5px;
        line-height: 1.3 !important;
        white-space: nowrap;
        margin: 0 !important;
        padding: 0 !important;
        overflow: visible !important;
    }

    .brand-sub {
        display: block !important;
        color: #748493 !important;
        font-size: 13px !important;
        margin: 3px 0 0 !important;
        letter-spacing: .02em;
        line-height: 1.5 !important;
        white-space: nowrap;
        overflow: visible !important;
    }

    /* Horizontal navigation */
    .st-key-top_navigation {
        width: 100%;
        min-height: 75px !important;
        height: auto !important;
        padding: 8px 0 10px !important;
        overflow: visible !important;
    }

    .st-key-top_navigation [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        min-height: 68px !important;
        overflow: visible !important;
    }

    .st-key-top_navigation [data-testid="column"] {
        min-width: 0 !important;
        min-height: 64px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        overflow: visible !important;
    }

    .st-key-top_navigation [data-testid="stButton"],
    .st-key-top_navigation [data-testid="stButton"] > div {
        width: 100% !important;
        min-height: 60px !important;
        height: auto !important;
        overflow: visible !important;
    }

    .st-key-top_navigation [data-testid="stButton"] button {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
        min-height: 55px !important;
        height: auto !important;
        box-sizing: border-box !important;
        background: transparent;
        color: #536B7D;
        border: 0;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        padding: 14px 8px !important;
        margin: 0 !important;
        box-shadow: none;
        font-size: 18px !important;
        font-weight: 700;
        line-height: 1.6 !important;
        white-space: nowrap !important;
        overflow: visible !important;
    }

    .st-key-top_navigation [data-testid="stButton"] button p {
        display: block !important;
        margin: 0 !important;
        padding: 0 !important;
        font-size: 18px !important;
        line-height: 1.45 !important;
        overflow: visible !important;
        white-space: nowrap !important;
    }

    .st-key-top_navigation [data-testid="stButton"] button:hover {
        background: #E8EFF4;
        color: #294F6B;
        border-bottom-color: #AFC5D5;
    }

    .st-key-top_navigation [data-testid="stButton"] button[kind="primary"] {
        background: transparent;
        color: #294F6B;
        border: 0;
        border-bottom: 3px solid #456B89;
        border-radius: 0;
        box-shadow: none;
    }

    .st-key-top_navigation [data-testid="stButton"] button:focus:not(:active) {
        color: #294F6B;
        border-bottom-color: #456B89;
        box-shadow: none;
    }

    .nav-divider {
        border: 0;
        border-top: 1px solid #D9E0E2;
        margin: 5px 0 27px;
    }

    /* Hero */
    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(112deg, #E4ECF1 0%, #F7F5EF 100%);
        border: 1px solid #D5E0E6;
        border-radius: 25px;
        padding: 38px 42px;
        margin: 8px 0 29px;
        box-shadow: 0 12px 30px rgba(32,56,75,.055);
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        border-radius: 50%;
        right: -75px;
        top: -115px;
        background: rgba(119,157,184,.13);
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,.82);
        color: #456B89;
        border: 1px solid #D0DDE5;
        padding: 7px 13px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .11em;
        margin-bottom: 15px;
    }

    .hero h1 {
        color: #20384B;
        font-size: clamp(32px, 5vw, 68px);
        line-height: 1.08;
        margin: 0 0 18px;
        font-weight: 850;
        max-width: 950px;
        letter-spacing: -0.045em;
    }

    .hero p { 
        color: #607485; 
        font-size: clamp(15px, 1.5vw, 18px);
        line-height: 1.7; 
        max-width: 850px; 
        margin: 0; 
        }
        
    .section-note { 
        color: #71808D; 
        font-size: 17px !important; 
        line-height: 1.7; 
        margin-bottom: 19px; 
        }

    /* Cards and panels */
    .info-card, .quick-info {
        background: #FFFFFF;
        border: 1px solid #DDE4E8;
        border-radius: 19px;
        box-shadow: 0 7px 22px rgba(32,56,75,.045);
    }

    .info-card { 
        padding: 22px 21px; 
        min-height: 124px; 
        border-top: 3px solid #AFC5D5; 
        }
        
    .info-card h4 { 
        color: #718393; 
        font-size: 15px !important; 
        margin: 0 0 13px; 
        font-weight: 800; 
        letter-spacing: .09em; 
        text-transform: uppercase; 
        }
        
    .info-card p { 
        color: #294B67; 
        font-size: clamp(23px, 2.3vw, 30px) !important; 
        font-weight: 850;     
        margin: 0;    
        letter-spacing: -.5px; 
        }

    .quick-info { 
        padding: 24px; 
        margin-bottom: 17px; 
        }
        
    .quick-info h4 { 
        color: #456B89; 
        margin-top: 0; 
        }
        
    .quick-info p { 
        color: #687987; 
        font-size: 14px;
        line-height: 1.75; 
        }

    /* Before You Check Guide Card (Redesigned - Larger Text, No Test Samples) */
    .guide-card {
        background: #FFFFFF;
        border: 1px solid #DCE3E7;
        border-top: 4px solid #345A78;
        border-radius: 19px;
        padding: 26px 24px;
        box-shadow: 0 7px 22px rgba(32,56,75,.045);
    }

    .guide-title {
        font-size: 24px;
        font-weight: 800;
        color: #20384B;
        margin: 0 0 18px 0;
        letter-spacing: -0.02em;
    }

    .guide-list {
        display: flex;
        flex-direction: column;
        gap: 14px;
    }

    .guide-item {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        background: #F8FAFC;
        border: 1px solid #E8EFF4;
        border-radius: 14px;
        padding: 16px;
    }

    .guide-item.warning {
        background: #FEFCE8;
        border-color: #FEF08A;
    }

    .guide-icon {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: #E3ECF2;
        color: #345A78;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 1px;
    }

    .guide-item.warning .guide-icon {
        background: #FEF08A;
        color: #B45309;
    }

    .guide-item h4 {
        margin: 0 0 5px 0 !important;
        font-size: 15.5px !important;
        font-weight: 750 !important;
        color: #20384B !important;
        letter-spacing: 0 !important;
    }

    .guide-item.warning h4 {
        color: #92400E !important;
    }

    .guide-item p {
        margin: 0 !important;
        font-size: 17px !important;
        line-height: 1.58 !important;
        color: #687987 !important;
    }

    .guide-item.warning p {
        color: #A16207 !important;
    }

    .best-line {
        background: linear-gradient(100deg, #E3ECF2, #EDF1EF);
        border: 1px solid #D2DEE5;
        border-left: 5px solid #456B89;
        padding: 17px 20px;
        border-radius: 14px;
        margin: 19px 0 23px;
        color: #355A76;
        font-size: 15px;
    }

    /* Result states */
    .result-box { padding: 23px; border-radius: 15px; text-align: center; font-size: 26px; font-weight: 800; margin-top: 18px; }
    .fake-result { background: #FCEDEC; color: #9D4545; border: 1px solid #EBCACA; }
    .real-result { background: #EAF4EE; color: #347052; border: 1px solid #C8DFD1; }

    /* Controls */
    .stButton button {
        background: #456B89;
        color: white;
        border: 1px solid #456B89;
        border-radius: 999px;
        font-weight: 750;
        padding: 10px 21px;
        min-height: 43px;
        box-shadow: 0 4px 10px rgba(69,107,137,.14);
    }

    .stButton button:hover {
        background: #345A78;
        border-color: #345A78;
        color: white;
    }

    .st-key-check_news_button button {
        background: #345A78 !important;
        border: 1px solid #345A78 !important;
    }

    .st-key-check_news_button button,
    .st-key-check_news_button button * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-size: 18px !important;
        font-weight: 750 !important;
    }

    .stTextInput input, .stTextArea textarea {
        background: #FFFFFF;
        border: 1px solid #D5DEE4;
        border-radius: 12px;
    }

    /* "News Title" & "News Content" */
    .stTextInput label p,
    .stTextArea label p {
        font-size: 20px !important;
        font-weight: 700 !important;
        color: #20384B !important;
        margin-bottom: 4px !important;
    }

    [data-testid="stAlert"] { border-radius: 13px; }

    /* Confusion matrix pill toggle (Count / Percent) */
    .st-key-cm_view [data-testid="stButtonGroup"] {
        background: #E8EFF4;
        border: 1px solid #D5E0E6;
        border-radius: 999px;
        padding: 4px;
        gap: 2px;
        display: inline-flex;
    }

    .st-key-cm_view button {
        background: transparent !important;
        border: 0 !important;
        border-radius: 999px !important;
        box-shadow: none !important;
        min-height: 34px !important;
        padding: 4px 20px !important;
        color: #456B89 !important;
        font-weight: 700 !important;
    }

    .st-key-cm_view button * {
        color: inherit !important;
        font-weight: 700 !important;
    }

    .st-key-cm_view button[kind="segmented_controlActive"],
    .st-key-cm_view button[aria-checked="true"],
    .st-key-cm_view button[aria-pressed="true"] {
        background: #456B89 !important;
        color: #FFFFFF !important;
    }

    /* Hide keyboard shortcut hints below text inputs */
    [data-testid="InputInstructions"] {
        display: none !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

# ============================================================
# ENGLISH LANGUAGE VALIDATION
# ============================================================

@st.cache_resource
def load_language_detector():
    return LanguageDetectorBuilder.from_languages(
        Language.ENGLISH,
        Language.MALAY,
        Language.INDONESIAN
    ).build()


def is_english_article(article_text):
    try:
        languages = detect_langs(article_text)
        primary = languages[0] if languages else None

        regional = load_language_detector().detect_language_of(article_text)

        general_code = primary.lang if primary is not None else "unknown"
        confidence = primary.prob if primary is not None else 0.0
        regional_name = regional.name if regional is not None else "UNKNOWN"

        print(
            f"[Language validation v2] "
            f"langdetect={general_code} ({confidence:.1%}), "
            f"lingua={regional_name}",
            flush=True
        )

        return (
            general_code == "en"
            and confidence >= 0.90
            and regional == Language.ENGLISH
        )

    except Exception as error:
        print(f"[Language validation v2] Detection failed: {error}", flush=True)
        return False

# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():
    if not METADATA_FILE.exists():
        return {}

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# LOAD MODEL PERFORMANCE
# ============================================================

@st.cache_data
def load_metrics():
    if not METRICS_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(METRICS_FILE)


# ============================================================
# LOAD CONFUSION MATRIX
# ============================================================

@st.cache_data
def load_confusion_matrix(file_path):
    if not file_path.exists():
        return pd.DataFrame()

    return pd.read_csv(file_path, index_col=0)


# ============================================================
# SYSTEM INFORMATION
# ============================================================

metadata = load_metadata()
metrics_df = load_metrics()

best_model = metadata.get("best_model", "Not available")

label_names = metadata.get(
    "label_names",
    {
        "0": "Real",
        "1": "Fake"
    }
)

model_name_mapping = {
    "Naive Bayes": "Naive Bayes",
    "Random Forest": "Random Forest",
    "Support Vector Machine": "SVM",
    "SVM": "SVM"
}

display_best_model = model_name_mapping.get(
    best_model,
    best_model
)


# ============================================================
# PAGE-LIKE HORIZONTAL NAVIGATION
# ============================================================

PAGES = ["Dashboard Overview", "News Checker", "About"]
if "current_page" not in st.session_state:
    st.session_state.current_page = PAGES[0]

nav_left, nav_right = st.columns([1.05, 2.2], vertical_alignment="center")

with nav_left:
    st.markdown(
        """
        <div class="top-brand">
            <div class="brand-mark">📰</div>
            <div>
                <div class="brand-name">FakeNews</div>
                <div class="brand-sub">Detection Dashboard</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with nav_right:
    with st.container(key="top_navigation"):
        nav_columns = st.columns(3, gap="small")
        for nav_column, page_name in zip(nav_columns, PAGES):
            with nav_column:
                if st.button(
                    page_name,
                    key=f"nav_{page_name.lower().replace(' ', '_')}",
                    type="primary" if st.session_state.current_page == page_name else "secondary",
                    use_container_width=True
                ):
                    st.session_state.current_page = page_name
                    st.rerun()

page = st.session_state.current_page
st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)


# ============================================================
# PAGE HEADER
# ============================================================

if page == "Dashboard Overview":
    st.markdown(
        """
        <div class="hero">
            <span class="hero-badge">TEXT-BASED MACHINE LEARNING</span>
            <h1>Understand the patterns<br>
            <span style="color: #557D9B;">behind online news.</span></h1>
            <p>Explore fake news classification using Natural Language Processing and machine learning, and compare the performance of three trained models.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    page_descriptions = {
        "News Checker": "Enter a news headline and article content to obtain a machine-learning classification.",
        "About": "Learn about the project, dataset, techniques and current limitations."
    }
    st.markdown(
        f"""
        <div class="hero" style="padding:25px 30px;">
            <span class="hero-badge">FAKE NEWS DETECTION PROJECT</span>
            <h1>{page}</h1>
            <p>{page_descriptions[page]}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# PAGE 1 — DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    # --------------------------------------------------------
    # SUMMARY CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>Dataset</h4>
                <p>WELFake</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>ML Models</h4>
                <p>3 Models</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h4>Classification</h4>
                <p>Fake / Real</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            f"""
            <div class="info-card">
                <h4>Best Model</h4>
                <p>{display_best_model}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Model Performance")

    st.markdown(
        '<p class="section-note">Accuracy, Precision, Recall and F1-Score of the three '
        'machine learning models, evaluated on the held-out test dataset.</p>',
        unsafe_allow_html=True
    )

    if metrics_df.empty or "model" not in metrics_df.columns:

        st.warning("Model performance data is not available.")

    else:

        metric_columns = {
            "Accuracy": "test_accuracy",
            "Precision": "test_precision",
            "Recall": "test_recall",
            "F1-Score": "test_f1_score"
        }

        display_names = {
            "Support Vector Machine": "SVM",
            "SVM": "SVM",
            "Random Forest": "Random Forest",
            "Naive Bayes": "Naive Bayes"
        }

        performance_df = metrics_df.copy()

        performance_df["model_display"] = (
            performance_df["model"]
            .map(display_names)
            .fillna(performance_df["model"])
        )

        performance_df = performance_df.set_index("model_display")

        model_display_order = ["SVM", "Random Forest", "Naive Bayes"]

        model_icons = {
            "SVM": "🖥️",
            "Random Forest": "🌳",
            "Naive Bayes": "〰️"
        }

        model_colors = {
            "SVM": "#345A78",
            "Random Forest": "#557D9B",
            "Naive Bayes": "#AFC5D5"
        }

        best_display = display_names.get(
            model_name_mapping.get(best_model, best_model),
            best_model
        )

        card_columns = st.columns(3, gap="large")

        for model_name, card_column in zip(model_display_order, card_columns):

            with card_column:

                if model_name in performance_df.index:

                    model_row = performance_df.loc[model_name]

                    if isinstance(model_row, pd.DataFrame):
                        model_row = model_row.iloc[0]

                    is_best = model_name == best_display

                    badge_html = ""
                    if is_best:
                        badge_html = (
                            '<span style="background:#E3ECF2;color:#294B67;padding:7px 12px;'
                            'border-radius:20px;font-size:13px;font-weight:800;white-space:nowrap;">'
                            '🏆 Best Model</span>'
                        )

                    bars_html = ""
                    for metric_name, metric_column in metric_columns.items():

                        if metric_column not in performance_df.columns:
                            continue

                        raw_score = pd.to_numeric(
                            model_row[metric_column],
                            errors="coerce"
                        )

                        if pd.isna(raw_score):
                            continue

                        score = (
                            float(raw_score) * 100
                            if float(raw_score) <= 1
                            else float(raw_score)
                        )

                        score = min(max(score, 0), 100)
                        bar_color = model_colors[model_name]

                        bars_html += (
                            f'<div style="margin-bottom:19px;">'
                            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px;">'
                            f'<span style="color:#294B67;font-size:17px;">{metric_name}</span>'
                            f'<span style="color:#20384B;font-size:18px;font-weight:800;">{score:.3f}%</span>'
                            f'</div>'
                            f'<div style="width:100%;height:11px;background:#E9EEF1;border-radius:20px;overflow:hidden;">'
                            f'<div style="width:{score}%;height:11px;background:{bar_color};border-radius:20px;"></div>'
                            f'</div>'
                            f'</div>'
                        )

                    card_html = (
                        f'<div style="background:#FFFFFF;border:1px solid #DCE3E7;border-radius:18px;padding:20px;min-height:380px;box-shadow:0 5px 18px rgba(32,56,75,.04);">'
                        f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:25px;flex-wrap:wrap;">'
                        f'<div style="width:55px;height:55px;min-width:55px;display:flex;align-items:center;justify-content:center;border-radius:15px;background:linear-gradient(145deg,#557D9B,#294B67);font-size:24px;">'
                        f'{model_icons[model_name]}'
                        f'</div>'
                        f'<div style="font-size:24px;font-weight:800;color:#20384B;">{model_name}</div>'
                        f'{badge_html}'
                        f'</div>'
                        f'{bars_html}'
                        f'</div>'
                    )

                    st.markdown(card_html, unsafe_allow_html=True)

                else:

                    st.warning(f"Performance data for {model_name} is unavailable.")

        avg_type = metadata.get("evaluation_average", "weighted")
        st.caption(
            f"Precision, Recall and F1-Score are {avg_type} averages. "
            "Higher values indicate better performance."
        )

    # --------------------------------------------------------
    # BEST MODEL HIGHLIGHT
    # --------------------------------------------------------

    highlight_html = textwrap.dedent(f"""
    <div style="background:linear-gradient(100deg,#E4ECF2,#D3E1EA);border:1px solid #D2DEE5;border-radius:16px;padding:20px;margin:20px 0 25px;display:flex;align-items:center;gap:18px;">
        <div style="width:55px;height:55px;min-width:55px;border-radius:50%;background:#D0DFE9;display:flex;align-items:center;justify-content:center;font-size:25px;">
            🏆
        </div>
        <div>
            <div style="color:#294B67;font-size:20px;font-weight:800;margin-bottom:5px;">
                Best Performing Model: {display_best_model}
            </div>
            <div style="color:#456B89;font-size:14px;">
                Selected based on the highest mean 5-fold cross-validation F1-score.
            </div>
        </div>
    </div>
    """).strip()

    st.markdown(highlight_html, unsafe_allow_html=True)

    # --------------------------------------------------------
    # CONFUSION MATRIX (3 models side by side)
    # --------------------------------------------------------

    st.subheader("Confusion Matrix")

    st.markdown(
        '<p class="section-note">The confusion matrix shows the number of correct and incorrect '
        'predictions made by each model for Fake and Real news.</p>',
        unsafe_allow_html=True
    )

    cm_view = st.segmented_control(
        "Display values as",
        ["Count", "Percent"],
        default="Count",
        key="cm_view",
        label_visibility="collapsed"
    ) or "Count"

    CM_MODELS = [
        ("SVM", "Support Vector Machine"),
        ("Random Forest", "Random Forest"),
        ("Naive Bayes", "Naive Bayes"),
    ]

    def read_cm(df):
        """Return ff, fr, rf, rr from a 2x2 confusion matrix (Fake = positive class)."""
        if df.empty or df.shape != (2, 2):
            return None
        labels = [str(x).lower() for x in df.index]
        fake_pos = next((i for i, lab in enumerate(labels) if "fake" in lab), 0)
        real_pos = 1 - fake_pos
        v = df.values
        return {
            "ff": int(v[fake_pos][fake_pos]),
            "fr": int(v[fake_pos][real_pos]),
            "rf": int(v[real_pos][fake_pos]),
            "rr": int(v[real_pos][real_pos]),
        }

    def cm_label(text):
        return (
            f'<div style="font-size:14px;color:#687987;'
            f'text-align:center;font-weight:700;">{text}</div>'
        )

    def cm_cell(count, row_total, kind):
        pct = count / row_total * 100 if row_total else 0
        main_value = f"{count:,}" if cm_view == "Count" else f"{pct:.1f}%"
        styles = {
            "correct": "background:#456B89;color:#FFFFFF;border:1px solid #456B89;",
            "missed":  "background:#D3E1EA;color:#20384B;border:1px solid #AFC5D5;",
            "flagged": "background:#E8EFF4;color:#20384B;border:1px solid #D5E0E6;",
        }
        return (
            f'<div style="{styles[kind]}border-radius:10px;padding:26px 4px;'
            f'text-align:center;line-height:1.3;">'
            f'<div style="font-size:24px;font-weight:800;">{main_value}</div>'
            f'</div>'
        )

    cm_data = {}
    for display_name, file_key in CM_MODELS:
        parsed = read_cm(load_confusion_matrix(CONFUSION_MATRIX_FILES[file_key]))
        if parsed:
            cm_data[display_name] = parsed

    if not cm_data:
        st.warning("Confusion matrix files were not found or are not 2x2.")
    else:
        cm_columns = st.columns(3, gap="large")
        missed_rates = {}

        for (display_name, _), cm_column in zip(CM_MODELS, cm_columns):
            with cm_column:
                if display_name not in cm_data:
                    st.warning(f"Confusion matrix for {display_name} is unavailable.")
                    continue

                d = cm_data[display_name]
                fake_total = d["ff"] + d["fr"]
                real_total = d["rf"] + d["rr"]
                missed_rates[display_name] = d["fr"] / fake_total * 100 if fake_total else 0

                is_best = display_name == display_best_model
                border = "2px solid #456B89" if is_best else "1px solid #DCE3E7"
                badge = (
                    '<span style="background:#E3ECF2;color:#294B67;'
                    'padding:4px 10px;border-radius:20px;font-size:13px;font-weight:800;'
                    'white-space:nowrap;">🏆 Best Model</span>'
                    if is_best else ""
                )

                grid = (
                    '<div style="display:grid;grid-template-columns:76px 1fr 1fr;'
                    'gap:6px;align-items:center;">'
                    + '<div></div>' + cm_label("Predicted Fake") + cm_label("Predicted Real")
                    + cm_label("Actual Fake")
                    + cm_cell(d["ff"], fake_total, "correct")
                    + cm_cell(d["fr"], fake_total, "missed")
                    + cm_label("Actual Real")
                    + cm_cell(d["rf"], real_total, "flagged")
                    + cm_cell(d["rr"], real_total, "correct")
                    + '</div>'
                )

                card_html = (
                    f'<div style="background:#FFFFFF;border:{border};border-radius:18px;'
                    f'padding:20px;box-shadow:0 5px 18px rgba(32,56,75,.04);">'
                    f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;flex-wrap:wrap;">'
                    f'<div style="font-size:24px;font-weight:800;color:#20384B;">{display_name}</div>'
                    f'{badge}'
                    f'</div>'
                    f'{grid}'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

        if len(missed_rates) >= 2:
            lowest = min(missed_rates, key=missed_rates.get)
            highest = max(missed_rates, key=missed_rates.get)
            st.markdown(
                f'<div class="best-line">💡 <b style="font-size:20px; font-weight:800">Best at Identifying Fake News</b><br>'
                f'<span style="font-size:17px;">{lowest} achieves the lowest false negative rate '
                f'({missed_rates[lowest]:.1f}%), meaning it is less likely to misclassify fake news '
                f'as real news compared to the other models.</span></div>',
                unsafe_allow_html=True
            )

        st.caption(
            "Rows represent actual labels, while columns represent predicted labels. "
            "Percentages are calculated within each actual class."
        )


# ============================================================
# PAGE 2 — NEWS CHECKER
# ============================================================
elif page == "News Checker":

    input_column, guide_column = st.columns(
        [1.7, 0.85],
        gap="large"
    )

    with input_column:

        title = st.text_input(
            "News Title",
            placeholder="Enter the news headline"
        )

        article = st.text_area(
            "News Content",
            height=350,
            placeholder="Paste the news article here"
        )

        analyse_button = st.button(
            "🔍 Check News",
            width="stretch",
            key="check_news_button"
        )

        if analyse_button:

            clean_title = title.strip()
            clean_article = article.strip()

            if not clean_title and not clean_article:
                st.error(
                    "Please enter a news title and article content."
                )

            elif not clean_title:
                st.warning("Please enter the news title.")

            elif not clean_article:
                st.warning(
                    "Please provide the news article content. "
                    "A title alone is not enough for classification."
                )

            elif len(clean_title) < 5:
                st.warning(
                    "The news title is too short. "
                    "Please enter a complete headline."
                )

            elif len(clean_article) < 50:
                st.warning(
                    "The article content is too short. "
                    "Please provide more information."
                )

            elif not is_english_article(clean_article):
                st.error(
                    "English-language article required. "
                    "This system only supports English news articles. "
                    "Please enter a complete article written in English."
                )

            elif not MODEL_FILE.exists():
                st.error(
                    "The trained model was not found. "
                    "Please run train_models.py first."
                )

            else:
                try:
                    combined_text = (
                        clean_title + " " + clean_article
                    ).strip()

                    model = load_model()

                    prediction = int(
                        model.predict([combined_text])[0]
                    )

                    prediction_name = label_names.get(
                        str(prediction),
                        str(prediction)
                    )

                    if prediction_name == "Fake":
                        st.markdown(
                            """
                            <div class="result-box fake-result">
                                ⚠️ LIKELY FAKE NEWS
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.info(
                            "The model identified this article as "
                            "likely fake based on textual patterns "
                            "learned from the training data."
                        )

                    else:
                        st.markdown(
                            """
                            <div class="result-box real-result">
                                ✅ LIKELY REAL NEWS
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.success(
                            "The model identified this article as "
                            "likely real based on textual patterns "
                            "learned from the training data."
                        )

                    st.warning(
                        "This result is a machine-learning prediction. "
                        "It does not confirm whether the information "
                        "is factually true or false."
                    )

                except Exception as error:
                    st.error(
                        f"An error occurred during classification: {error}"
                    )

    with guide_column:

        st.markdown(
            textwrap.dedent("""
            <div class="guide-card">
                <div class="guide-title">BEFORE YOU CHECK</div>
                <div class="guide-list">
                    <div class="guide-item">
                        <div class="guide-icon">
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                                <polyline points="14 2 14 8 20 8"></polyline>
                                <line x1="16" y1="13" x2="8" y2="13"></line>
                                <line x1="16" y1="17" x2="8" y2="17"></line>
                            </svg>
                        </div>
                        <div>
                            <h5>Complete Article</h5>
                            <p>Include both the headline and full article body for better accuracy.</p>
                        </div>
                    </div>
                    <div class="guide-item">
                        <div class="guide-icon">
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                <circle cx="12" cy="12" r="10"></circle>
                                <line x1="2" y1="12" x2="22" y2="12"></line>
                                <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path>
                            </svg>
                        </div>
                        <div>
                            <h5>English Language Only</h5>
                            <p>The model was trained exclusively on English news articles.</p>
                        </div>
                    </div>
                    <div class="guide-item warning">
                        <div class="guide-icon">
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
                                <line x1="12" y1="9" x2="12" y2="13"></line>
                                <line x1="12" y1="17" x2="12.01" y2="17"></line>
                            </svg>
                        </div>
                        <div>
                            <h5>Important Disclaimer</h5>
                            <p>Predictions rely on learned text patterns and do not fact-check live online sources.</p>
                        </div>
                    </div>
                </div>
            </div>
            """),
            unsafe_allow_html=True
        )


# ============================================================
# PAGE 3 — ABOUT
# ============================================================

elif page == "About":

    cleaning = metadata.get("dataset_cleaning", {})
    dist = cleaning.get("class_distribution", {})

    def fmt(value):
        return f"{int(value):,}" if isinstance(value, (int, float)) else "N/A"

    raw_usable = cleaning.get("usable_rows", 0)
    raw_fake = dist.get("Fake", 0)
    raw_real = dist.get("Real", 0)

    usable_articles = fmt(raw_usable)
    fake_articles = fmt(raw_fake)
    real_articles = fmt(raw_real)

    # Kira peratusan secara dinamik untuk progress bar
    total_valid = (raw_fake + raw_real) if isinstance(raw_fake, (int, float)) and isinstance(raw_real, (int, float)) else 0
    fake_pct = round((raw_fake / total_valid) * 100, 1) if total_valid > 0 else 50.0
    real_pct = round((raw_real / total_valid) * 100, 1) if total_valid > 0 else 50.0

    # --------------------------------------------------------
    # ABOUT PAGE STYLING (LARASAN FONT LEBIH BESAR)
    # --------------------------------------------------------

    st.html("""
    <style>
    .about-section {
        background: #FFFFFF;
        border: 1px solid #DCE3E7;
        border-radius: 16px;
        padding: 26px 28px;
        box-sizing: border-box;
        box-shadow: 0 2px 6px rgba(32, 56, 75, 0.03);
    }

    .about-card-equal {
        min-height: 390px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    .about-label {
        color: #557D9B;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .about-heading {
        color: #20384B;
        font-size: 24px;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .about-description {
        color: #687987;
        font-size: 17px !important;
        line-height: 1.75;
        margin: 0;
    }

    /* Progress Bar Dataset */
    .dist-bar-container {
        width: 100%;
        height: 10px;
        background: #EEF2F5;
        border-radius: 99px;
        overflow: hidden;
        display: flex;
        margin-bottom: 16px;
    }

    .dist-bar-fake {
        background: #E06D6D;
        height: 100%;
    }

    .dist-bar-real {
        background: #48A885;
        height: 100%;
    }

    .about-stat {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #EFF3F6;
        font-size: 17px;
    }

    .about-stat:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }

    .about-stat-label {
        color: #687987;
        display: flex;
        align-items: center;
        gap: 9px;
    }

    .dot-fake {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #E06D6D;
        display: inline-block;
    }

    .dot-real {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #48A885;
        display: inline-block;
    }

    .about-stat-value {
        color: #20384B;
        font-weight: 800;
    }

    .about-stat-pct {
        color: #8E9CA6;
        font-weight: 500;
        font-size: 16px;
        margin-left: 4px;
    }

    /* Model Chips */
    .model-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #F0F5F8;
        border: 1px solid #DCE5EC;
        color: #294B67;
        padding: 9px 15px;
        border-radius: 10px;
        font-size: 17px;
        font-weight: 700;
        margin: 0 7px 9px 0;
    }

    .model-chip-highlight {
        background: #E3EEF5;
        border: 1px solid #A8C4D8;
        color: #1D3B53;
    }

    .algo-footer {
        padding-top: 16px;
        border-top: 1px solid #EFF3F6;
    }

    .feature-badge-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        font-size: 13.5px;
    }

    .feature-badge {
        background: #F1F5F8;
        color: #294B67;
        padding: 5px 11px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 14px;
    }

    /* Limitations */
    .about-limit {
        display: flex;
        gap: 15px;
        align-items: flex-start;
        color: #687987;
        font-size: 17px;
        line-height: 1.7;
        margin-bottom: 16px;
    }

    .about-limit:last-child {
        margin-bottom: 0;
    }

    .limit-badge {
        flex-shrink: 0;
        width: 28px;
        height: 28px;
        border-radius: 8px;
        background: #F0F4F7;
        color: #46657D;
        font-size: 12.5px;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-top: 2px;
    }
    </style>
    """)

    # --------------------------------------------------------
    # 01 — PROJECT PURPOSE
    # --------------------------------------------------------

    st.html("""
    <div class="about-section" style="margin-bottom: 18px;">
        <div class="about-label">01 / Project Overview</div>
        <div class="about-heading">Project Purpose</div>
        <p class="about-description">
            This project aims to develop a machine learning-based system
            to classify English news articles as Fake or Real using
            text-based features.
        </p>
    </div>
    """)

    # --------------------------------------------------------
    # 02 & 03 — DATASET AND MACHINE LEARNING MODELS
    # --------------------------------------------------------

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.html(f"""
        <div class="about-section about-card-equal">
            <div>
                <div class="about-label">02 / Data</div>
                <div class="about-heading" style="margin-bottom: 4px;">Dataset</div>
                <p class="about-description" style="margin-bottom: 18px; font-size: 14px;">
                    WELFake Dataset
                </p>

                <div style="
                    color:#20384B;
                    font-size:40px;
                    font-weight:800;
                    line-height: 1.1;
                    margin-bottom:6px;
                ">{usable_articles}</div>

                <div style="
                    color:#82909A;
                    font-size:13.5px;
                    margin-bottom:22px;
                ">Usable articles after preprocessing</div>
            </div>

            <div style="padding-top: 16px; border-top: 1px solid #EFF3F6;">
                <div class="dist-bar-container">
                    <div class="dist-bar-fake" style="width: {fake_pct}%;"></div>
                    <div class="dist-bar-real" style="width: {real_pct}%;"></div>
                </div>

                <div class="about-stat">
                    <span class="about-stat-label"><span class="dot-fake"></span>Fake articles</span>
                    <span class="about-stat-value">{fake_articles} <span class="about-stat-pct">({fake_pct}%)</span></span>
                </div>

                <div class="about-stat">
                    <span class="about-stat-label"><span class="dot-real"></span>Real articles</span>
                    <span class="about-stat-value">{real_articles} <span class="about-stat-pct">({real_pct}%)</span></span>
                </div>
            </div>
        </div>
        """)

    with col2:
        st.html("""
        <div class="about-section about-card-equal">
            <div>
                <div class="about-label">03 / Algorithms</div>
                <div class="about-heading">Machine Learning Models</div>
                <p class="about-description" style="margin-bottom: 18px;">
                    The following machine learning algorithms were
                    implemented and evaluated in this project:
                </p>

                <div style="margin-bottom: 14px;">
                    <span class="model-chip">Naive Bayes</span>
                    <span class="model-chip">Random Forest</span>
                    <span class="model-chip model-chip-highlight">Support Vector Machine</span>
                </div>
            </div>

            <div class="algo-footer">
                <div class="feature-badge-row">
                    <span style="color: #687987; font-weight: 600;">Feature Extraction</span>
                    <span class="feature-badge">TF-IDF Vectorization</span>
                </div>
                <p class="about-description" style="font-size: 13.5px; line-height: 1.65;">
                    Each model was trained on preprocessed text features to classify news articles into Fake or Real categories.
                </p>
            </div>
        </div>
        """)

    # --------------------------------------------------------
    # 04 — SYSTEM LIMITATIONS
    # --------------------------------------------------------

    st.html("""
    <div class="about-section" style="margin-top: 18px;">
        <div class="about-label">04 / Scope</div>
        <div class="about-heading" style="margin-bottom: 16px;">System Limitations</div>

        <div class="about-limit">
            <span class="limit-badge">01</span>
            <span>
                The system does not perform real-time news verification
                or search external sources to verify article claims.
            </span>
        </div>

        <div class="about-limit">
            <span class="limit-badge">02</span>
            <span>
                Predictions are based on patterns learned from the
                training dataset and may not generalise to unfamiliar
                news content.
            </span>
        </div>

        <div class="about-limit">
            <span class="limit-badge">03</span>
            <span>
                The system is designed for English-language news articles.
            </span>
        </div>
    </div>
    """)

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <p style="
        text-align:center;
        color:#87939C;
        font-size:12px;
        padding:8px;
    ">
        Machine Learning-Based Misinformation Detection in Online News
    </p>
    """,
    unsafe_allow_html=True
)
