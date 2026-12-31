"""
app.py - Portal Pencarian Berita Sepakbola (Semantic & Hybrid Search)
Tugas 3 Temu Kembali Informasi Modern
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. RESOLUSI PATH OTOMATIS (MENCEGAH FileNotFoundError DI STREAMLIT CLOUD)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
for p in (str(BASE_DIR), str(BASE_DIR.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ir_core import BM25Index, TFIDFIndex, rrf_fuse  # noqa: E402


def resolve_path(rel_path: str) -> Path:
    """Cari file/folder relatif terhadap lokasi app.py, parent folder, atau CWD."""
    candidates = [
        BASE_DIR / rel_path,
        BASE_DIR.parent / rel_path,
        Path(rel_path),
    ]
    for c in candidates:
        if c.exists():
            return c
    return BASE_DIR / rel_path


DATA_PATH = resolve_path("data/dataset_preprocessed.csv")
OUT_DIR = resolve_path("outputs")

# ---------------------------------------------------------------------------
# 2. KONFIGURASI HALAMAN & CUSTOM CSS (TAMPILAN WEBSITE MODERN)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BolaSearch — Semantic Search Berita Sepakbola",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Bersihkan ruang kosong atas & sembunyikan footer bawaan */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    footer {visibility: hidden;}

    /* Hero Banner ala Website Portal */
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #064e3b 55%, #047857 100%);
        padding: 2.2rem 2.4rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(4, 120, 87, 0.22);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0 0 0.4rem 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 1rem;
        color: #d1fae5;
        margin: 0 0 1.2rem 0;
        line-height: 1.5;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #ecfdf5;
    }

    /* Kartu Hasil Berita */
    .news-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .news-card:hover {
        border-color: #10b981;
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.12);
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }
    .card-title {
        font-size: 1.12rem;
        font-weight: 700;
        line-height: 1.35;
        margin: 0;
    }
    .card-title a {
        text-decoration: none;
        color: inherit;
    }
    .card-title a:hover {
        color: #10b981;
        text-decoration: underline;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 0.65rem;
        font-size: 0.8rem;
    }
    .badge-rank {
        background: #0f172a;
        color: #ffffff;
        padding: 0.18rem 0.6rem;
        border-radius: 6px;
        font-weight: 700;
    }
    .badge-league {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
    }
    .badge-score {
        background: linear-gradient(90deg, #059669, #10b981);
        color: #ffffff;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .card-snippet {
        font-size: 0.93rem;
        line-height: 1.6;
        opacity: 0.9;
        margin-bottom: 0.75rem;
    }
    .card-link {
        display: inline-block;
        font-size: 0.85rem;
        font-weight: 600;
        color: #10b981 !important;
        text-decoration: none;
    }
    .card-link:hover {
        text-decoration: underline;
    }

    /* Footer Kustom */
    .custom-footer {
        text-align: center;
        margin-top: 2.5rem;
        padding-top: 1.2rem;
        border-top: 1px solid rgba(148, 163, 184, 0.2);
        font-size: 0.85rem;
        opacity: 0.7;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. PEMUATAN DATA & MODEL (CACHED)
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset(path_str: str):
    df = pd.read_csv(path_str)
    df["content"] = df["content"].fillna("").astype(str)
    df["clean_content"] = df["clean_content"].fillna("").astype(str)
    return df


@st.cache_data
def load_eval_tables(out_dir_str: str):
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
def build_classic_indexes(df):
    bm25 = BM25Index(df["doc_id"], df["clean_content"])
    tfidf = TFIDFIndex(df["doc_id"], df["clean_content"])
    return bm25, tfidf


@st.cache_resource
def load_semantic_model(model_name="intfloat/multilingual-e5-small"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


@st.cache_data
def compute_doc_embeddings(_model, texts):
    passages = ["passage: " + t for t in texts]
    return _model.encode(passages, normalize_embeddings=True, show_progress_bar=False)


def extract_category(url: str) -> str:
    m = re.search(r"/sepakbola/([^/]+)/", str(url))
    return m.group(1).replace("-", " ").title() if m else "Umum"


def highlight_html(text: str, query: str, max_len: int = 320) -> str:
    snippet = text[:max_len].strip() + ("..." if len(text) > max_len else "")
    tokens = sorted(
        {w for w in re.findall(r"[a-zA-Z0-9]{3,}", query)},
        key=len,
        reverse=True,
    )
    for t in tokens:
        snippet = re.sub(
            rf"(?i)\b({re.escape(t)})\b",
            r"<mark style='background:#fef08a;color:#0f172a;padding:0 3px;border-radius:3px;'>\1</mark>",
            snippet,
        )
    return snippet


# ---------------------------------------------------------------------------
# 4. VALIDASI DATASET
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(
        f"File dataset tidak ditemukan di `{DATA_PATH}`.\n\n"
        f"Pastikan folder `data/dataset_preprocessed.csv` sudah terunggah di repositori GitHub Anda."
    )
    st.stop()

df = load_dataset(str(DATA_PATH))
df["kategori"] = df["url"].apply(extract_category)
doc_map = df.set_index("doc_id").to_dict("index")
bm25, tfidf = build_classic_indexes(df)

# ---------------------------------------------------------------------------
# 5. SIDEBAR PENGATURAN
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚽ BolaSearch")
    st.caption("Mesin Pencari Berita Sepakbola Berbasis AI & IR")
    st.markdown("---")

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

    st.markdown("---")
    st.markdown("**Info Sistem**")
    st.caption(f"• Koleksi: {len(df)} artikel sepakbola")
    st.caption("• Model: `intfloat/multilingual-e5-small`")
    st.caption("• Fusion: Reciprocal Rank Fusion (RRF)")

# ---------------------------------------------------------------------------
# 6.
