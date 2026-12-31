"""
app.py - BolaSearch: Portal Pencarian Berita Sepakbola (Semantic & Hybrid Search)
Tugas 3 Temu Kembali Informasi Modern - Koleksi Berita Sepakbola
"""
import html
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. RESOLUSI PATH OTOMATIS (MENCEGAH FileNotFoundError DI STREAMLIT CLOUD)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
for candidate_dir in (str(BASE_DIR), str(BASE_DIR.parent)):
    if candidate_dir not in sys.path:
        sys.path.insert(0, candidate_dir)

from ir_core import BM25Index, TFIDFIndex, rrf_fuse  # noqa: E402


def resolve_path(rel_path: str) -> Path:
    """Cari file/folder relatif terhadap lokasi app.py, parent folder, atau CWD."""
    candidates = [
        BASE_DIR / rel_path,
        BASE_DIR.parent / rel_path,
        Path(rel_path),
    ]
    for path in candidates:
        if path.exists():
            return path
    return BASE_DIR / rel_path


DATA_PATH = resolve_path("data/dataset_preprocessed.csv")
QUERIES_PATH = resolve_path("data/queries.csv")
OUT_DIR = resolve_path("outputs")
MODEL_NAME = "intfloat/multilingual-e5-small"

# ---------------------------------------------------------------------------
# 2. KONFIGURASI HALAMAN & HELPER HTML
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BolaSearch - Semantic Search Berita Sepakbola",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(markup: str) -> None:
    """Hapus indentasi awal per baris agar Markdown tidak mengira blok HTML sebagai kode."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def safe_url(url: str) -> str:
    """Pastikan URL aman sebelum dipasang ke atribut href."""
    raw = str(url).strip()
    if raw.startswith(("http://", "https://")):
        return html.escape(raw, quote=True)
    return "#"


def extract_category(url: str) -> str:
    m = re.search(r"/sepakbola/([^/]+)/", str(url))
    return m.group(1).replace("-", " ").title() if m else "Umum"


def normalize_query_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def league_badge_style(kategori: str) -> tuple[str, str, str]:
    """Kembalikan (background, text_color, border_color) untuk tiap kategori liga."""
    palette = {
        "Liga Inggris": ("#e0e7ff", "#3730a3", "#c7d2fe"),
        "Liga Indonesia": ("#fee2e2", "#b91c1c", "#fecaca"),
        "Liga Spanyol": ("#fef3c7", "#b45309", "#fde68a"),
        "Liga Italia": ("#dbeafe", "#1d4ed8", "#bfdbfe"),
        "Liga Jerman": ("#f1f5f9", "#334155", "#cbd5e1"),
    }
    return palette.get(kategori, ("#ccfbf1", "#0f766e", "#99f6e4"))


def method_accent_color(method_name: str) -> str:
    mapping = {
        "BM25": "#2563eb",
        "TF-IDF (VSM)": "#7c3aed",
        "Semantic (E5-Small)": "#d97706",
        "Hybrid (BM25 + Semantic RRF)": "#059669",
    }
    return mapping.get(method_name, "#0d9488")


def clean_article_text(text: str) -> str:
    """Bersihkan sisa teks boilerplate hasil crawling agar cuplikan rapi."""
    cleaned = str(text)
    cleaned = re.sub(r"(?i)ADVERTISEMENT\s*", " ", cleaned)
    cleaned = re.sub(r"(?i)SCROLL TO CONTINUE WITH CONTENT\s*", " ", cleaned)
    cleaned = re.sub(r"(?i)Saksikan Live DetikPagi\s*:?\s*", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_snippet_html(text: str, query: str, max_len: int = 320) -> tuple[str, list[str]]:
    """Ambil cuplikan terbaik di sekitar kata kunci, lakukan escape HTML, lalu beri highlight."""
    cleaned = clean_article_text(text)
    tokens = sorted(
        {w.lower() for w in re.findall(r"[a-zA-Z0-9]{2,}", query) if w.lower() not in {"dan", "yang", "di", "ke", "dari", "pada", "untuk", "ini", "itu", "nya"}},
        key=len,
        reverse=True,
    )
    matched_tokens = [
        t for t in tokens if re.search(rf"(?i)\b{re.escape(t)}\b", cleaned)
    ]

    if len(cleaned) <= max_len:
        snippet = cleaned
    else:
        start = 0
        if matched_tokens:
            first_match = None
            for t in matched_tokens:
                m = re.search(rf"(?i)\b{re.escape(t)}\b", cleaned)
                if m and (first_match is None or m.start() < first_match):
                    first_match = m.start()
            if first_match is not None and first_match > 90:
                start = max(0, first_match - 80)
                space_pos = cleaned.find(" ", start)
                if space_pos != -1 and space_pos - start < 25:
                    start = space_pos + 1
        end = min(len(cleaned), start + max_len)
        if end < len(cleaned):
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + 80:
                end = last_space
        prefix = "... " if start > 0 else ""
        suffix = " ..." if end < len(cleaned) else ""
        snippet = prefix + cleaned[start:end].strip() + suffix

    escaped = html.escape(snippet)
    for t in matched_tokens:
        escaped = re.sub(
            rf"(?i)\b({re.escape(html.escape(t))})\b",
            r"<mark class='hl-word'>\1</mark>",
            escaped,
        )
    return escaped, sorted(matched_tokens)


# ---------------------------------------------------------------------------
# 3. CUSTOM CSS (TEMA PORTAL SEPAKBOLA MODERN & BERWARNA)
# ---------------------------------------------------------------------------
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* Latar Utama Bersih, Cerah, & Modern */
    .stApp {
        background: linear-gradient(165deg, #ecfdf5 0%, #eff6ff 42%, #f8fafc 100%) !important;
        color: #0f172a !important;
        font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    }
    [data-testid="stHeader"] {
        background: rgba(236, 253, 245, 0.72) !important;
        backdrop-filter: blur(8px);
    }
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px !important;
    }
    footer {visibility: hidden;}

    /* Pastikan teks utama selalu kontras tinggi */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label, .stApp .stMarkdown,
    [data-testid="stCaptionContainer"] {
        color: #0f172a;
        font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    /* Sidebar Navy-Emerald Stadion */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b192c 0%, #0f2942 46%, #065f46 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-testid="stSidebar"] * {
        font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(167, 243, 208, 0.25) !important;
    }
    /* Dropdown & Multiselect di dalam Sidebar agar tetap terbaca */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.96) !important;
        color: #0f172a !important;
        border-radius: 10px !important;
        border: 1px solid #99f6e4 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-baseweb="select"] input {
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background-color: #059669 !important;
        color: #ffffff !important;
        border-radius: 999px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] span {
        color: #ffffff !important;
    }
    /* Brand Box Sidebar */
    .sidebar-brand {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(167, 243, 208, 0.26);
        border-radius: 14px;
        padding: 1rem 1.05rem;
        margin-bottom: 1.1rem;
    }
    .sidebar-brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0 0 0.2rem 0;
        letter-spacing: -0.3px;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #a7f3d0 !important;
        margin: 0;
        line-height: 1.4;
    }
    .sidebar-info-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.55rem;
        margin-top: 0.8rem;
    }
    .sidebar-stat {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        padding: 0.55rem 0.6rem;
        text-align: center;
    }
    .sidebar-stat-num {
        font-size: 1.15rem;
        font-weight: 800;
        color: #fbbf24 !important;
        line-height: 1.1;
    }
    .sidebar-stat-lbl {
        font-size: 0.68rem;
        color: #d1fae5 !important;
        margin-top: 0.18rem;
    }

    /* Hero Banner Stadion Modern */
    .hero-box {
        background:
            radial-gradient(circle at 88% 20%, rgba(251, 191, 36, 0.24) 0%, transparent 40%),
            radial-gradient(circle at 12% 85%, rgba(16, 185, 129, 0.35) 0%, transparent 45%),
            repeating-linear-gradient(
                115deg,
                rgba(255, 255, 255, 0.03) 0px,
                rgba(255, 255, 255, 0.03) 24px,
                transparent 24px,
                transparent 48px
            ),
            linear-gradient(135deg, #0b192c 0%, #065f46 56%, #0284c7 100%);
        padding: 2.1rem 2.3rem;
        border-radius: 20px;
        color: #ffffff !important;
        margin-bottom: 1.4rem;
        border-bottom: 4px solid #fbbf24;
        box-shadow: 0 14px 36px rgba(6, 95, 70, 0.22);
    }
    .hero-eyebrow {
        display: inline-block;
        background: rgba(251, 191, 36, 0.18);
        border: 1px solid rgba(251, 191, 36, 0.45);
        color: #fde68a !important;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.6px;
        margin: 0 0 0.45rem 0;
        color: #ffffff !important;
        line-height: 1.18;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #e0f2fe !important;
        margin: 0 0 1.2rem 0;
        line-height: 1.55;
        max-width: 780px;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.26);
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.79rem;
        font-weight: 600;
        color: #ffffff !important;
        backdrop-filter: blur(4px);
    }
    .hero-pill-gold {
        background: rgba(251, 191, 36, 0.22);
        border-color: rgba(251, 191, 36, 0.55);
        color: #fef3c7 !important;
    }

    /* Styling Tabs menjadi Navigasi Modern */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: #ffffff;
        padding: 0.42rem;
        border-radius: 14px;
        border: 1px solid #cbd5e1;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 1.15rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 10px;
        padding: 0 1.2rem;
        font-weight: 700;
        font-size: 0.92rem;
        color: #475569 !important;
        background: transparent;
        border: none !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #059669 !important;
        background: #ecfdf5;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #059669 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.28);
    }
    .stTabs [aria-selected="true"] p {
        color: #ffffff !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Input Pencarian Utama */
    .stTextInput > div > div > input {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 2px solid #cbd5e1 !important;
        border-radius: 12px !important;
        padding: 0.72rem 1rem !important;
        font-size: 0.96rem !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .stTextInput > div > div > input:focus {
        border-color: #059669 !important;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18) !important;
    }

    /* Tombol Utama & Tombol Contoh Kueri */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #059669 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        height: 48px !important;
        box-shadow: 0 6px 16px rgba(5, 150, 105, 0.25) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 20px rgba(2, 132, 199, 0.3) !important;
    }
    .stButton > button[kind="secondary"] {
        background: #ffffff !important;
        color: #0f766e !important;
        border: 1.5px solid #99f6e4 !important;
        border-radius: 999px !important;
        font-size: 0.79rem !important;
        font-weight: 600 !important;
        padding: 0.38rem 0.75rem !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background: #059669 !important;
        color: #ffffff !important;
        border-color: #059669 !important;
    }
    .stButton > button[kind="secondary"]:hover p {
        color: #ffffff !important;
    }

    /* KPI Ringkasan Pencarian & Dataset */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.9rem 0 1.25rem 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.28rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #64748b;
        margin-top: 0.15rem;
    }

    /* Kartu Hasil Berita */
    .news-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #059669;
        border-radius: 15px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    .news-card:hover {
        transform: translateY(-2px);
        border-color: #10b981;
        box-shadow: 0 10px 26px rgba(5, 150, 105, 0.13);
    }
    .news-card-gold {
        border-left-color: #d97706;
    }
    .news-card-compact {
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.75rem;
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.85rem;
        margin-bottom: 0.45rem;
    }
    .card-title {
        font-size: 1.1rem;
        font-weight: 700;
        line-height: 1.38;
        margin: 0;
        color: #0f172a;
    }
    .card-title a {
        text-decoration: none !important;
        color: #0f172a !important;
    }
    .card-title a:hover {
        color: #059669 !important;
        text-decoration: underline !important;
    }
    .score-box {
        min-width: 112px;
        text-align: right;
    }
    .badge-score {
        display: inline-block;
        background: linear-gradient(90deg, #059669 0%, #0284c7 100%);
        color: #ffffff !important;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .score-bar-track {
        width: 100%;
        height: 6px;
        background: #e2e8f0;
        border-radius: 999px;
        margin-top: 0.35rem;
        overflow: hidden;
    }
    .score-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #10b981 0%, #0284c7 100%);
        border-radius: 999px;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.42rem;
        margin-bottom: 0.65rem;
        font-size: 0.77rem;
    }
    .badge-rank {
        background: #0f172a;
        color: #ffffff !important;
        padding: 0.18rem 0.6rem;
        border-radius: 6px;
        font-weight: 700;
    }
    .badge-rank-top {
        background: linear-gradient(90deg, #d97706, #f59e0b);
        color: #ffffff !important;
    }
    .badge-league {
        padding: 0.18rem 0.68rem;
        border-radius: 999px;
        font-weight: 700;
    }
    .badge-rel {
        background: #dcfce7;
        color: #15803d !important;
        border: 1px solid #86efac;
        padding: 0.16rem 0.62rem;
        border-radius: 999px;
        font-weight: 700;
    }
    .badge-nonrel {
        background: #ffe4e6;
        color: #be123c !important;
        border: 1px solid #fda4af;
        padding: 0.16rem 0.62rem;
        border-radius: 999px;
        font-weight: 700;
    }
    .badge-meta {
        color: #64748b;
        font-weight: 500;
    }
    .card-snippet {
        font-size: 0.92rem;
        line-height: 1.62;
        color: #334155;
        margin-bottom: 0.78rem;
    }
    .hl-word {
        background: #fef08a;
        color: #0f172a;
        padding: 0 3px;
        border-radius: 4px;
        font-weight: 600;
    }
    .card-footer-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        padding-top: 0.55rem;
        border-top: 1px dashed #e2e8f0;
    }
    .chip-info {
        display: inline-block;
        background: #f1f5f9;
        color: #475569;
        padding: 0.16rem 0.58rem;
        border-radius: 6px;
        font-size: 0.73rem;
        font-weight: 600;
        margin-right: 0.35rem;
    }
    .card-link {
        font-size: 0.84rem;
        font-weight: 700;
        color: #0284c7 !important;
        text-decoration: none !important;
    }
    .card-link:hover {
        color: #059669 !important;
        text-decoration: underline !important;
    }

    /* Header Kolom Perbandingan Metode */
    .method-header {
        padding: 0.6rem 0.95rem;
        border-radius: 10px;
        color: #ffffff !important;
        font-weight: 700;
        font-size: 0.94rem;
        margin: 0.35rem 0 0.65rem 0;
        box-shadow: 0 4px 10px rgba(15, 23, 42, 0.08);
    }

    /* Kotak Informasi / Status Kosong */
    .info-banner {
        background: #ffffff;
        border: 1.5px dashed #94a3b8;
        border-radius: 14px;
        padding: 1.6rem;
        text-align: center;
        color: #475569;
        margin: 0.8rem 0;
    }

    /* Section Title Accent */
    .section-heading {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0.3rem 0 0.7rem 0;
        padding-left: 0.75rem;
        border-left: 4px solid #059669;
    }

    /* Kotak Tabel & Dataframe */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #cbd5e1;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }

    /* Footer Kustom */
    .custom-footer {
        background: linear-gradient(90deg, #0b192c 0%, #065f46 100%);
        color: #e2e8f0 !important;
        text-align: center;
        margin-top: 2.5rem;
        padding: 1.1rem 1.4rem;
        border-radius: 14px;
        font-size: 0.84rem;
        border-top: 3px solid #fbbf24;
    }
    .custom-footer strong {
        color: #ffffff !important;
    }
    </style>
    """
)


# ---------------------------------------------------------------------------
# 4. PEMUATAN DATA, GROUND TRUTH, & MODEL (CACHED)
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset(path_str: str) -> pd.DataFrame:
    df_loaded = pd.read_csv(path_str)
    df_loaded["title"] = df_loaded["title"].fillna("Tanpa Judul").astype(str)
    df_loaded["url"] = df_loaded["url"].fillna("").astype(str)
    df_loaded["content"] = df_loaded["content"].fillna("").astype(str)
    df_loaded["clean_content"] = df_loaded["clean_content"].fillna("").astype(str)
    df_loaded["kategori"] = df_loaded["url"].apply(extract_category)
    return df_loaded


@st.cache_data
def load_ground_truth(path_str: str) -> dict[str, dict]:
    p = Path(path_str)
    if not p.exists():
        return {}
    qdf = pd.read_csv(p)
    gt_map = {}
    for _, row in qdf.iterrows():
        q_key = normalize_query_key(row.get("query", ""))
        rel_raw = str(row.get("relevant_docs", ""))
        rel_set = {x.strip() for x in rel_raw.split(";") if x.strip()}
        if q_key:
            gt_map[q_key] = {
                "query_id": str(row.get("query_id", "")),
                "tipe": str(row.get("tipe", "")),
                "relevant_docs": rel_set,
                "n_rel": len(rel_set),
            }
    return gt_map


@st.cache_data
def load_eval_tables(out_dir_str: str) -> dict[str, pd.DataFrame]:
    out_dir = Path(out_dir_str)
    tables = {}
    mapping = {
        "all": out_dir / "hasil_metrik_rata2_semua.csv",
        "kw": out_dir / "hasil_metrik_kata_kunci.csv",
        "pf": out_dir / "hasil_metrik_parafrasa.csv",
        "pq": out_dir / "hasil_metrik_per_query.csv",
    }
    for key, path in mapping.items():
        if path.exists():
            tables[key] = pd.read_csv(path)
    return tables


@st.cache_resource
def build_classic_indexes(doc_ids: tuple[str, ...], clean_texts: tuple[str, ...]):
    bm25_idx = BM25Index(doc_ids, clean_texts)
    tfidf_idx = TFIDFIndex(doc_ids, clean_texts)
    return bm25_idx, tfidf_idx


@st.cache_resource
def load_semantic_model(model_name: str = MODEL_NAME):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@st.cache_data
def compute_doc_embeddings(_model, model_name: str, texts: tuple[str, ...]) -> np.ndarray:
    passages = ["passage: " + clean_article_text(t) for t in texts]
    return _model.encode(passages, normalize_embeddings=True, show_progress_bar=False)


# ---------------------------------------------------------------------------
# 5. VALIDASI & INISIALISASI DATA
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(
        f"File dataset tidak ditemukan di `{DATA_PATH}`. "
        "Pastikan folder `data/dataset_preprocessed.csv` sudah ada di repositori GitHub Anda."
    )
    st.stop()

df = load_dataset(str(DATA_PATH))
gt_lookup = load_ground_truth(str(QUERIES_PATH))
doc_map = df.set_index("doc_id").to_dict("index")
bm25, tfidf = build_classic_indexes(
    tuple(df["doc_id"].tolist()),
    tuple(df["clean_content"].tolist()),
)


# ---------------------------------------------------------------------------
# 6. SIDEBAR PENGATURAN
# ---------------------------------------------------------------------------
with st.sidebar:
    render_html(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">⚽ BolaSearch</div>
            <div class="sidebar-brand-sub">Portal Pencarian Berita Sepakbola Berbasis AI &amp; Information Retrieval</div>
            <div class="sidebar-info-grid">
                <div class="sidebar-stat">
                    <div class="sidebar-stat-num">{len(df)}</div>
                    <div class="sidebar-stat-lbl">Artikel Valid</div>
                </div>
                <div class="sidebar-stat">
                    <div class="sidebar-stat-num">{df["kategori"].nunique()}</div>
                    <div class="sidebar-stat-lbl">Kategori Liga</div>
                </div>
                <div class="sidebar-stat">
                    <div class="sidebar-stat-num">{len(gt_lookup)}</div>
                    <div class="sidebar-stat-lbl">Kueri Uji</div>
                </div>
                <div class="sidebar-stat">
                    <div class="sidebar-stat-num">4</div>
                    <div class="sidebar-stat-lbl">Metode IR</div>
                </div>
            </div>
        </div>
        """
    )

    st.markdown("### Pengaturan Pencarian")
    method = st.selectbox(
        "Metode Pencarian",
        [
            "Hybrid (BM25 + Semantic RRF)",
            "Semantic (E5-Small)",
            "BM25",
            "TF-IDF (VSM)",
            "Bandingkan Semua Metode",
        ],
    )
    top_k = st.slider("Jumlah Hasil (Top-K)", min_value=3, max_value=15, value=5)
    k_rrf = st.slider("Konstanta RRF (k)", min_value=10, max_value=100, value=60, step=10)

    kategori_filter = st.multiselect(
        "Filter Kategori Liga",
        options=sorted(df["kategori"].unique()),
        default=[],
        placeholder="Semua Liga",
    )

    show_gt = st.checkbox(
        "Tampilkan label ground truth",
        value=True,
        help="Menandai Relevan / Tidak Relevan jika kueri cocok dengan data/queries.csv",
    )

    st.markdown("---")
    st.markdown("**Informasi Sistem**")
    st.caption(f"Model Semantic: {MODEL_NAME}")
    st.caption("Parameter BM25: k1 = 1.5, b = 0.75")
    st.caption("Fusion: Reciprocal Rank Fusion (RRF)")
    st.caption("Tugas 3 - Temu Kembali Informasi Modern")


# ---------------------------------------------------------------------------
# 7. HERO BANNER
# ---------------------------------------------------------------------------
render_html(
    f"""
    <div class="hero-box">
        <div class="hero-eyebrow">Information Retrieval Modern</div>
        <div class="hero-title">⚽ BolaSearch — Semantic News Engine</div>
        <div class="hero-sub">
            Cari berita sepakbola Indonesia dan Eropa lebih cepat dan tepat menggunakan perbandingan
            pencarian klasik (BM25 &amp; TF-IDF), Semantic Search berbasis Transformer, dan Hybrid Search (RRF).
        </div>
        <div class="hero-pills">
            <span class="hero-pill hero-pill-gold">{len(df)} Artikel Terindeks</span>
            <span class="hero-pill">{df["kategori"].nunique()} Kategori Liga</span>
            <span class="hero-pill">Multilingual-E5-Small</span>
            <span class="hero-pill">Hybrid RRF</span>
        </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# 8. FUNGSI PENCARIAN
# ---------------------------------------------------------------------------
def run_search(
    selected_method: str, query_text: str, limit: int, rrf_k: int
) -> tuple[list[tuple[str, float]], dict[str, int], dict[str, int], str | None]:
    """Jalankan pencarian sesuai metode, kembalikan (hasil, bm25_rank_map, sem_rank_map, pesan_error)."""
    allowed_ids = (
        set(df[df["kategori"].isin(kategori_filter)]["doc_id"])
        if kategori_filter
        else set(df["doc_id"])
    )

    bm25_res = bm25.search(query_text)
    bm25_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(bm25_res, 1)}
    sem_ranks: dict[str, int] = {}

    if selected_method == "BM25":
        raw_res = bm25_res
    elif selected_method == "TF-IDF (VSM)":
        raw_res = tfidf.search(query_text)
    else:
        try:
            model = load_semantic_model(MODEL_NAME)
            doc_emb = compute_doc_embeddings(
                model, MODEL_NAME, tuple(df["content"].tolist())
            )
            q_emb = model.encode(["query: " + query_text], normalize_embeddings=True)[0]
            scores = doc_emb @ q_emb
            order = np.argsort(scores)[::-1]
            sem_res = [(df.iloc[i]["doc_id"], float(scores[i])) for i in order]
            sem_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(sem_res, 1)}
        except Exception as exc:
            return [], bm25_ranks, sem_ranks, f"Gagal memuat model semantic `{MODEL_NAME}`: {exc}"

        if selected_method == "Semantic (E5-Small)":
            raw_res = sem_res
        else:
            raw_res = rrf_fuse([bm25_res, sem_res], k_rrf=rrf_k)

    filtered = [(d, s) for d, s in raw_res if d in allowed_ids]
    return filtered[:limit], bm25_ranks, sem_ranks, None


def compute_bar_width(score: float, max_score: float, selected_method: str) -> int:
    if max_score <= 0 or score <= 0:
        return 4
    if selected_method in ("TF-IDF (VSM)", "Semantic (E5-Small)"):
        return int(max(6, min(100, round(score * 100))))
    return int(max(6, min(100, round((score / max_score) * 100))))


def render_plot_grouped_bar(eval_df: pd.DataFrame, title: str):
    cols_plot = [c for c in ["P@5", "R@5", "MRR", "AP@10", "NDCG@10"] if c in eval_df.columns]
    if not cols_plot or "metode" not in eval_df.columns:
        return None
    colors = ["#2563eb", "#059669", "#7c3aed", "#d97706", "#0891b2"]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    x = np.arange(len(cols_plot))
    n_methods = len(eval_df)
    width = 0.72 / max(n_methods, 1)

    for idx, (_, row) in enumerate(eval_df.iterrows()):
        offset = (idx - (n_methods - 1) / 2) * width
        vals = [float(row[c]) for c in cols_plot]
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=str(row["metode"]),
            color=colors[idx % len(colors)],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#0f172a",
            )

    ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(cols_plot, fontsize=9, fontweight="bold", color="#334155")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Skor Metrik", fontsize=9, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return fig


def render_league_chart(series_counts: pd.Series):
    palette_map = {
        "Liga Inggris": "#4338ca",
        "Liga Indonesia": "#dc2626",
        "Liga Spanyol": "#d97706",
        "Liga Italia": "#0284c7",
        "Liga Jerman": "#334155",
    }
    sorted_s = series_counts.sort_values(ascending=True)
    colors = [palette_map.get(lbl, "#059669") for lbl in sorted_s.index]

    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")
    bars = ax.barh(sorted_s.index, sorted_s.values, color=colors, height=0.62, edgecolor="white")
    for bar, val in zip(bars, sorted_s.values):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{int(val)} artikel",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )
    ax.set_xlim(0, sorted_s.max() * 1.22)
    ax.set_title("Distribusi Artikel per Kategori Liga", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlabel("Jumlah Artikel", fontsize=9, color="#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 9. NAVIGASI TAB UTAMA (TANPA EMOTICON LAIN)
# ---------------------------------------------------------------------------
tab_search, tab_eval, tab_data = st.tabs(
    ["Pencarian Berita", "Evaluasi Metrik IR", "Eksplorasi Koleksi"]
)

# --- TAB 1: PENCARIAN ---
with tab_search:
    DEFAULT_QUERY = "pemain MU dihukum karena mengkritik petinggi klub"
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = DEFAULT_QUERY

    # Callback aman dijalankan sebelum widget query_input dirender ulang
    def set_query(new_query: str) -> None:
        st.session_state["query_input"] = new_query

    col_in, col_btn = st.columns([5.2, 1.1])
    with col_in:
        query = st.text_input(
            "Cari berita sepakbola:",
            key="query_input",
            label_visibility="collapsed",
            placeholder="Ketik kata kunci atau kalimat pertanyaan (contoh: kiper keturunan bangga bela skuad garuda)...",
        )
    with col_btn:
        st.button("Cari Berita", type="primary", use_container_width=True)

    st.caption("Coba contoh kueri cepat:")
    contoh_list = [
        ("MU kritik petinggi", "pemain MU dihukum karena mengkritik petinggi klub"),
        ("Gelandang Liverpool", "pelanggaran keras gelandang liverpool diusir wasit"),
        ("Bus pemain muda Persib", "insiden kekerasan terhadap kendaraan rombongan pemain muda persib"),
        ("Vinicius El Clasico", "vinicius kartu merah diskors el clasico"),
        ("Kiper skuad Garuda", "kiper keturunan akhirnya bangga membela skuad garuda"),
    ]
    chip_cols = st.columns(len(contoh_list))
    for i, (label_btn, full_q) in enumerate(contoh_list):
        chip_cols[i].button(
            label_btn,
            key=f"chip_{i}",
            on_click=set_query,
            args=(full_q,),
            use_container_width=True,
        )

    query_clean = query.strip()
    if not query_clean:
        render_html(
            """
            <div class="info-banner">
                <strong>Siap mencari berita sepakbola.</strong><br>
                Ketik kata kunci atau kalimat pertanyaan di kolom atas, atau klik salah satu contoh kueri cepat.
            </div>
            """
        )
    else:
        gt_info = gt_lookup.get(normalize_query_key(query_clean))
        rel_set = gt_info["relevant_docs"] if gt_info else set()

        if method == "Bandingkan Semua Metode":
            render_html(
                f'<div class="section-heading">Perbandingan Top-{top_k} Metode untuk: "{html.escape(query_clean)}"</div>'
            )
            if gt_info and show_gt:
                st.caption(
                    f"Kueri dikenali sebagai {gt_info['query_id']} ({gt_info['tipe']}) dengan "
                    f"{gt_info['n_rel']} dokumen relevan pada ground truth."
                )

            all_methods = [
                "BM25",
                "TF-IDF (VSM)",
                "Semantic (E5-Small)",
                "Hybrid (BM25 + Semantic RRF)",
            ]
            cols = st.columns(2)
            for idx, m in enumerate(all_methods):
                with cols[idx % 2]:
                    accent = method_accent_color(m)
                    render_html(
                        f'<div class="method-header" style="background:{accent};">{html.escape(m)}</div>'
                    )
                    with st.spinner(f"Menjalankan {m}..."):
                        res, _, _, err = run_search(m, query_clean, top_k, k_rrf)
                    if err:
                        st.warning(err)
                        continue
                    if not res:
                        st.info("Tidak ada berita yang cocok dengan filter liga.")
                        continue
                    max_s = max(s for _, s in res) if res else 1.0
                    for rank, (doc_id, score) in enumerate(res, 1):
                        info = doc_map[doc_id]
                        bg_l, fg_l, br_l = league_badge_style(info["kategori"])
                        bar_w = compute_bar_width(score, max_s, m)
                        gt_badge = ""
                        if gt_info and show_gt:
                            if doc_id in rel_set:
                                gt_badge = '<span class="badge-rel">Relevan</span>'
                            else:
                                gt_badge = '<span class="badge-nonrel">Tidak Relevan</span>'
                        rank_cls = "badge-rank badge-rank-top" if rank == 1 else "badge-rank"
                        render_html(
                            f"""
                            <div class="news-card news-card-compact" style="border-left-color:{accent};">
                                <div class="card-header">
                                    <div class="card-title" style="font-size:0.95rem;">
                                        <a href="{safe_url(info['url'])}" target="_blank" rel="noopener noreferrer">{rank}. {html.escape(info['title'])}</a>
                                    </div>
                                    <div class="score-box" style="min-width:86px;">
                                        <span class="badge-score" style="background:{accent};font-size:0.72rem;">{score:.4f}</span>
                                        <div class="score-bar-track"><div class="score-bar-fill" style="width:{bar_w}%;background:{accent};"></div></div>
                                    </div>
                                </div>
                                <div class="badge-row" style="margin-bottom:0;">
                                    <span class="{rank_cls}">{html.escape(doc_id)}</span>
                                    <span class="badge-league" style="background:{bg_l};color:{fg_l};border:1px solid {br_l};">{html.escape(info['kategori'])}</span>
                                    {gt_badge}
                                </div>
                            </div>
                            """
                        )
        else:
            t0 = time.perf_counter()
            with st.spinner(f"Mencari berita terbaik dengan {method}..."):
                results, bm25_ranks, sem_ranks, err = run_search(
                    method, query_clean, top_k, k_rrf
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if err:
                st.error(err)
            else:
                top_score = results[0][1] if results else 0.0
                if gt_info and show_gt:
                    n_hits = sum(1 for d, _ in results if d in rel_set)
                    gt_card_lbl = f"Relevan ({gt_info['query_id']})"
                    gt_card_val = f"{n_hits} / {len(results)}" if results else "0 / 0"
                    gt_card_sub = f"Tipe: {gt_info['tipe']} ({gt_info['n_rel']} total)"
                else:
                    gt_card_lbl = "Hasil Ditemukan"
                    gt_card_val = f"{len(results)} artikel"
                    gt_card_sub = f"Dari {len(df)} artikel terindeks"

                render_html(
                    f"""
                    <div class="kpi-grid">
                        <div class="kpi-card" style="border-top:4px solid #2563eb;">
                            <div class="kpi-label">Metode Aktif</div>
                            <div class="kpi-value" style="font-size:1.05rem;">{html.escape(method)}</div>
                            <div class="kpi-sub">Menampilkan Top-{top_k}</div>
                        </div>
                        <div class="kpi-card" style="border-top:4px solid #059669;">
                            <div class="kpi-label">Skor Tertinggi</div>
                            <div class="kpi-value" style="color:#059669;">{top_score:.4f}</div>
                            <div class="kpi-sub">Peringkat #1 saat ini</div>
                        </div>
                        <div class="kpi-card" style="border-top:4px solid #d97706;">
                            <div class="kpi-label">{html.escape(gt_card_lbl)}</div>
                            <div class="kpi-value" style="color:#b45309;">{html.escape(gt_card_val)}</div>
                            <div class="kpi-sub">{html.escape(gt_card_sub)}</div>
                        </div>
                        <div class="kpi-card" style="border-top:4px solid #0891b2;">
                            <div class="kpi-label">Waktu Pencarian</div>
                            <div class="kpi-value" style="color:#0e7490;">{elapsed_ms:.0f} ms</div>
                            <div class="kpi-sub">Termasuk pemeringkatan</div>
                        </div>
                    </div>
                    """
                )

                if not results:
                    render_html(
                        """
                        <div class="info-banner">
                            Tidak ada berita yang cocok dengan filter kategori liga saat ini.
                            Coba kosongkan filter di panel samping.
                        </div>
                        """
                    )
                else:
                    max_score = max(s for _, s in results)
                    for rank, (doc_id, score) in enumerate(results, 1):
                        info = doc_map[doc_id]
                        bg_l, fg_l, br_l = league_badge_style(info["kategori"])
                        snippet_html, matched = build_snippet_html(info["content"], query_clean)
                        crawl_date = str(info.get("crawl_date", ""))[:10]
                        bar_w = compute_bar_width(score, max_score, method)

                        card_cls = "news-card news-card-gold" if rank == 1 else "news-card"
                        rank_cls = "badge-rank badge-rank-top" if rank == 1 else "badge-rank"

                        gt_badge = ""
                        if gt_info and show_gt:
                            if doc_id in rel_set:
                                gt_badge = '<span class="badge-rel">Relevan</span>'
                            else:
                                gt_badge = '<span class="badge-nonrel">Tidak Relevan</span>'

                        chips = []
                        if matched:
                            shown = ", ".join(matched[:4])
                            chips.append(f'<span class="chip-info">Kata cocok: {html.escape(shown)}</span>')
                        if method == "Hybrid (BM25 + Semantic RRF)":
                            r_b = bm25_ranks.get(doc_id, "-")
                            r_s = sem_ranks.get(doc_id, "-")
                            chips.append(f'<span class="chip-info">BM25 #{r_b} | Semantic #{r_s}</span>')
                        elif doc_id in bm25_ranks and method == "BM25":
                            chips.append(f'<span class="chip-info">Peringkat leksikal #{bm25_ranks[doc_id]}</span>')
                        chips_html = "".join(chips)

                        render_html(
                            f"""
                            <div class="{card_cls}">
                                <div class="card-header">
                                    <div class="card-title">
                                        <a href="{safe_url(info['url'])}" target="_blank" rel="noopener noreferrer">{html.escape(info['title'])}</a>
                                    </div>
                                    <div class="score-box">
                                        <span class="badge-score">Skor: {score:.4f}</span>
                                        <div class="score-bar-track"><div class="score-bar-fill" style="width:{bar_w}%;"></div></div>
                                    </div>
                                </div>
                                <div class="badge-row">
                                    <span class="{rank_cls}">#{rank} - {html.escape(doc_id)}</span>
                                    <span class="badge-league" style="background:{bg_l};color:{fg_l};border:1px solid {br_l};">{html.escape(info['kategori'])}</span>
                                    {gt_badge}
                                    <span class="badge-meta">Diambil: {html.escape(crawl_date)}</span>
                                </div>
                                <div class="card-snippet">{snippet_html}</div>
                                <div class="card-footer-row">
                                    <div>{chips_html}</div>
                                    <a class="card-link" href="{safe_url(info['url'])}" target="_blank" rel="noopener noreferrer">Baca artikel selengkapnya</a>
                                </div>
                            </div>
                            """
                        )

# --- TAB 2: EVALUASI METRIK ---
with tab_eval:
    render_html('<div class="section-heading">Performa Sistem Information Retrieval (Q1-Q15)</div>')
    tables = load_eval_tables(str(OUT_DIR))
    if not tables:
        st.info("File hasil evaluasi di folder `outputs/` belum ditemukan.")
    else:
        if "all" in tables and not tables["all"].empty:
            best_p5 = tables["all"]["P@5"].max() if "P@5" in tables["all"].columns else 0.0
            best_p5_m = tables["all"].loc[tables["all"]["P@5"].idxmax(), "metode"] if "P@5" in tables["all"].columns else "-"
            best_ap10 = tables["all"]["AP@10"].max() if "AP@10" in tables["all"].columns else 0.0
            best_ndcg10 = tables["all"]["NDCG@10"].max() if "NDCG@10" in tables["all"].columns else 0.0
            best_mrr = tables["all"]["MRR"].max() if "MRR" in tables["all"].columns else 0.0

            render_html(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card" style="border-top:4px solid #2563eb;">
                        <div class="kpi-label">P@5 Terbaik</div>
                        <div class="kpi-value" style="color:#1d4ed8;">{best_p5:.4f}</div>
                        <div class="kpi-sub">Metode: {html.escape(str(best_p5_m))}</div>
                    </div>
                    <div class="kpi-card" style="border-top:4px solid #059669;">
                        <div class="kpi-label">AP@10 Terbaik</div>
                        <div class="kpi-value" style="color:#047857;">{best_ap10:.4f}</div>
                        <div class="kpi-sub">Rata-rata 15 kueri</div>
                    </div>
                    <div class="kpi-card" style="border-top:4px solid #7c3aed;">
                        <div class="kpi-label">NDCG@10 Terbaik</div>
                        <div class="kpi-value" style="color:#6d28d9;">{best_ndcg10:.4f}</div>
                        <div class="kpi-sub">Kualitas urutan Top-10</div>
                    </div>
                    <div class="kpi-card" style="border-top:4px solid #d97706;">
                        <div class="kpi-label">MRR Tertinggi</div>
                        <div class="kpi-value" style="color:#b45309;">{best_mrr:.4f}</div>
                        <div class="kpi-sub">Posisi relevan pertama</div>
                    </div>
                </div>
                """
            )

            st.markdown("#### Ringkasan Rata-rata Semua Kueri (Q1-Q15)")
            st.dataframe(tables["all"], use_container_width=True, hide_index=True)
            fig_all = render_plot_grouped_bar(tables["all"], "Perbandingan Metrik Evaluasi - Semua Kueri (Q1-Q15)")
            if fig_all is not None:
                st.pyplot(fig_all, use_container_width=True)
                plt.close(fig_all)

        c1, c2 = st.columns(2)
        with c1:
            if "kw" in tables:
                st.markdown("#### Kueri Kata Kunci (Q1-Q10)")
                st.dataframe(tables["kw"], use_container_width=True, hide_index=True)
                fig_kw = render_plot_grouped_bar(tables["kw"], "Kueri Kata Kunci (Q1-Q10)")
                if fig_kw is not None:
                    st.pyplot(fig_kw, use_container_width=True)
                    plt.close(fig_kw)
        with c2:
            if "pf" in tables:
                st.markdown("#### Kueri Parafrasa / Semantik (Q11-Q15)")
                st.dataframe(tables["pf"], use_container_width=True, hide_index=True)
                fig_pf = render_plot_grouped_bar(tables["pf"], "Kueri Parafrasa (Q11-Q15)")
                if fig_pf is not None:
                    st.pyplot(fig_pf, use_container_width=True)
                    plt.close(fig_pf)

        if "pq" in tables:
            with st.expander("Lihat rincian skor per kueri (Q1-Q15)"):
                st.dataframe(tables["pq"], use_container_width=True, hide_index=True)

# --- TAB 3: EKSPLORASI DATASET ---
with tab_data:
    render_html('<div class="section-heading">Statistik &amp; Daftar Koleksi Berita Sepakbola</div>')
    word_counts = df["clean_content"].str.split().str.len()
    avg_words = float(word_counts.mean())
    total_tokens = int(word_counts.sum())
    vocab_size = len({tok for doc in df["clean_content"] for tok in doc.split()})

    render_html(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card" style="border-top:4px solid #059669;">
                <div class="kpi-label">Total Artikel Valid</div>
                <div class="kpi-value" style="color:#047857;">{len(df)}</div>
                <div class="kpi-sub">Sumber: detikSport</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #2563eb;">
                <div class="kpi-label">Kategori Liga</div>
                <div class="kpi-value" style="color:#1d4ed8;">{df["kategori"].nunique()}</div>
                <div class="kpi-sub">Inggris, Indonesia, Eropa</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #d97706;">
                <div class="kpi-label">Rata-rata Panjang</div>
                <div class="kpi-value" style="color:#b45309;">{avg_words:.1f}</div>
                <div class="kpi-sub">Kata per artikel bersih</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #7c3aed;">
                <div class="kpi-label">Kosakata Unik</div>
                <div class="kpi-value" style="color:#6d28d9;">{vocab_size:,}</div>
                <div class="kpi-sub">Total {total_tokens:,} token</div>
            </div>
        </div>
        """
    )

    fig_league = render_league_chart(df["kategori"].value_counts())
    st.pyplot(fig_league, use_container_width=True)
    plt.close(fig_league)

    st.markdown("#### Jelajahi Artikel")
    f_col1, f_col2 = st.columns([3, 1.5])
    with f_col1:
        filter_judul = st.text_input(
            "Filter judul berita:",
            placeholder="Ketik kata kunci judul...",
            key="dataset_filter_input",
        )
    with f_col2:
        filter_liga_tab = st.selectbox(
            "Filter liga:",
            options=["Semua Liga"] + sorted(df["kategori"].unique()),
            key="dataset_league_filter",
        )

    view_df = df[["doc_id", "title", "kategori", "crawl_date", "url"]].copy()
    view_df["crawl_date"] = view_df["crawl_date"].astype(str).str[:10]
    if filter_liga_tab != "Semua Liga":
        view_df = view_df[view_df["kategori"] == filter_liga_tab]
    if filter_judul.strip():
        view_df = view_df[
            view_df["title"].str.contains(filter_judul.strip(), case=False, regex=False, na=False)
        ]

    st.caption(f"Menampilkan {len(view_df)} dari {len(df)} artikel.")
    st.dataframe(
        view_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "url": st.column_config.LinkColumn("Tautan Artikel", display_text="Buka berita"),
            "doc_id": "ID",
            "title": "Judul Berita",
            "kategori": "Kategori Liga",
            "crawl_date": "Tanggal Crawl",
        },
    )


# ---------------------------------------------------------------------------
# 10. FOOTER
# ---------------------------------------------------------------------------
render_html(
    """
    <div class="custom-footer">
        ⚽ <strong>BolaSearch</strong> — Tugas 3 Temu Kembali Informasi Modern
        &nbsp;|&nbsp; Mas Dicky Putra Sanjaya (202210370311167)
        &nbsp;|&nbsp; Universitas Muhammadiyah Malang
    </div>
    """
)
