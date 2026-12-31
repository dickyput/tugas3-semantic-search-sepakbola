"""
app.py - Prototipe Interaktif Semantic Search & Hybrid Search (Streamlit)
Tugas 3 Temu Kembali Informasi Modern - Koleksi Berita Sepakbola
"""
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from ir_core import BM25Index, TFIDFIndex, rrf_fuse

# ---------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Semantic Search Sepakbola",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# STYLING TAMBAHAN
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .result-card {
        padding: 1rem 1.2rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 0.85rem;
        background-color: rgba(255, 255, 255, 0.02);
    }
    .score-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: #16a34a;
        color: #ffffff;
        margin-left: 0.4rem;
    }
    .meta-text {
        font-size: 0.85rem;
        color: #888;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# PATH DATA & OUTPUTS
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/dataset_preprocessed.csv")
QUERIES_PATH = Path("data/queries.csv")
OUT_DIR = Path("outputs")

# ---------------------------------------------------------------------------
# FUNGSI PEMUATAN DATA & MODEL (CACHED)
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df["content"] = df["content"].fillna("").astype(str)
    df["clean_content"] = df["clean_content"].fillna("").astype(str)
    return df

@st.cache_data
def load_eval_tables():
    tables = {}
    mapping = {
        "all": OUT_DIR / "hasil_metrik_rata2_semua.csv",
        "kw": OUT_DIR / "hasil_metrik_kata_kunci.csv",
        "pf": OUT_DIR / "hasil_metrik_parafrasa.csv",
        "pq": OUT_DIR / "hasil_metrik_per_query.csv",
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

def highlight_terms(text: str, query: str) -> str:
    tokens = sorted({w for w in re.findall(r"[a-zA-Z0-9]{3,}", query)}, key=len, reverse=True)
    snippet = text[:450].strip() + ("..." if len(text) > 450 else "")
    for t in tokens:
        snippet = re.sub(
            rf"(?i)({re.escape(t)})",
            r"****",
            snippet,
        )
    return snippet

def extract_category(url: str) -> str:
    m = re.search(r"/sepakbola/([^/]+)/", str(url))
    return m.group(1).replace("-", " ").title() if m else "Umum"

# ---------------------------------------------------------------------------
# INISIALISASI DATA
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"File dataset tidak ditemukan di `{DATA_PATH}`. Pastikan folder `data/` sudah ada.")
    st.stop()

df = load_dataset()
df["kategori"] = df["url"].apply(extract_category)
doc_map = df.set_index("doc_id").to_dict("index")
bm25, tfidf = build_classic_indexes(df)

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Pengaturan")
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
    )
    st.markdown("---")
    st.markdown(f"**Total Dokumen:** {len(df)} artikel")
    st.markdown("**Model Semantic:** `intfloat/multilingual-e5-small`")
    st.caption("Tugas 3 — Temu Kembali Informasi Modern")

# ---------------------------------------------------------------------------
# HEADER & TAB UTAMA
# ---------------------------------------------------------------------------
st.title("⚽ Semantic Search & Hybrid Search Berita Sepakbola")
st.caption("Prototipe pencarian dokumen berita sepak bola membandingkan BM25, TF-IDF/VSM, Semantic Search, dan Hybrid (RRF).")

tab_search, tab_eval, tab_data = st.tabs(["🔎 Pencarian", "📊 Evaluasi Metrik", "📁 Eksplorasi Dataset"])

# ---------------------------------------------------------------------------
# FUNGSI PENCARIAN
# ---------------------------------------------------------------------------
def run_search(selected_method: str, query_text: str, limit: int, rrf_k: int):
    allowed_ids = (
        set(df[df["kategori"].isin(kategori_filter)]["doc_id"])
        if kategori_filter
        else set(df["doc_id"])
    )

    if selected_method == "BM25":
        raw_res = bm25.search(query_text)
    elif selected_method == "TF-IDF (VSM)":
        raw_res = tfidf.search(query_text)
    else:
        model = load_semantic_model()
        doc_emb = compute_doc_embeddings(model, df["content"].tolist())
        q_emb = model.encode(["query: " + query_text], normalize_embeddings=True)[0]
        scores = doc_emb @ q_emb
        order = np.argsort(scores)[::-1]
        sem_res = [(df.iloc[i]["doc_id"], float(scores[i])) for i in order]
        if selected_method == "Semantic (E5-Small)":
            raw_res = sem_res
        else:
            bm25_res = bm25.search(query_text)
            raw_res = rrf_fuse([bm25_res, sem_res], k_rrf=rrf_k)

    filtered = [(d, s) for d, s in raw_res if d in allowed_ids]
    return filtered[:limit]

# ---------------------------------------------------------------------------
# TAB 1: PENCARIAN
# ---------------------------------------------------------------------------
with tab_search:
    contoh_kueri = [
        "pemain MU dihukum karena mengkritik petinggi klub",
        "pelanggaran keras gelandang liverpool diusir wasit",
        "insiden kekerasan terhadap kendaraan rombongan pemain muda persib",
        "persib dewa united imbang comeback",
        "vinicius kartu merah diskors el clasico",
    ]
    pilihan_contoh = st.selectbox("Pilih contoh kueri (opsional):", ["— Ketik kueri sendiri —"] + contoh_kueri)
    default_q = "" if pilihan_contoh == "— Ketik kueri sendiri —" else pilihan_contoh
    query = st.text_input(
        "Masukkan kata kunci atau kalimat pertanyaan:",
        value=default_q or "pemain MU dihukum karena mengkritik petinggi klub",
        placeholder="Contoh: kiper keturunan akhirnya bangga membela skuad garuda",
    )

    if st.button("Cari Dokumen", type="primary") or query:
        if not query.strip():
            st.warning("Silakan masukkan kueri pencarian terlebih dahulu.")
        elif method == "Bandingkan Semua Metode":
            st.subheader(f"Perbandingan Top-{top_k} Hasil untuk: *"{query}"*")
            cols = st.columns(2)
            all_methods = ["BM25", "TF-IDF (VSM)", "Semantic (E5-Small)", "Hybrid (BM25 + Semantic RRF)"]
            for idx, m in enumerate(all_methods):
                with cols[idx % 2]:
                    st.markdown(f"### {m}")
                    with st.spinner(f"Menjalankan {m}..."):
                        res = run_search(m, query, top_k, k_rrf)
                    for rank, (doc_id, score) in enumerate(res, 1):
                        info = doc_map[doc_id]
                        st.markdown(
                            f"**{rank}. [{doc_id}] {info['title']}** "
                            f"<span class='score-badge'>{score:.4f}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"{info['kategori']} • [Baca artikel]({info['url']})")
                    st.markdown("---")
        else:
            with st.spinner(f"Mencari dengan {method}..."):
                results = run_search(method, query, top_k, k_rrf)
            st.subheader(f"Top-{len(results)} Hasil Pencarian ({method})")
            if not results:
                st.info("Tidak ada dokumen yang cocok dengan filter kategori saat ini.")
            for rank, (doc_id, score) in enumerate(results, 1):
                info = doc_map[doc_id]
                with st.container():
                    st.markdown(
                        f"<div class='result-card'>"
                        f"<strong>#{rank} [{doc_id}] {info['title']}</strong>"
                        f"<span class='score-badge'>Skor: {score:.4f}</span>"
                        f"<div class='meta-text'>Kategori: {info['kategori']} • Tanggal crawl: {str(info.get('crawl_date', ''))[:10]}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    with st.expander("Lihat cuplikan isi artikel", expanded=(rank <= 2)):
                        st.markdown(highlight_terms(info["content"], query))
                        st.markdown(f"🔗 [Buka artikel sumber]({info['url']})")

# ---------------------------------------------------------------------------
# TAB 2: EVALUASI METRIK
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Hasil Evaluasi Kinerja Sistem IR (Q1–Q15)")
    tables = load_eval_tables()
    if not tables:
        st.info("File hasil evaluasi di folder `outputs/` belum ditemukan.")
    else:
        if "all" in tables:
            st.markdown("#### Rata-rata Semua Kueri (Q1–Q15)")
            st.dataframe(tables["all"], use_container_width=True)
            chart_df = tables["all"].set_index("metode")
            cols_plot = [c for c in ["P@5", "R@5", "MRR", "AP@10", "NDCG@10"] if c in chart_df.columns]
            if cols_plot:
                st.bar_chart(chart_df[cols_plot])
        col1, col2 = st.columns(2)
        with col1:
            if "kw" in tables:
                st.markdown("#### Kueri Kata Kunci (Q1–Q10)")
                st.dataframe(tables["kw"], use_container_width=True)
        with col2:
            if "pf" in tables:
                st.markdown("#### Kueri Parafrasa (Q11–Q15)")
                st.dataframe(tables["pf"], use_container_width=True)
        if "pq" in tables:
            with st.expander("Lihat detail skor per kueri"):
                st.dataframe(tables["pq"], use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: EKSPLORASI DATASET
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Ringkasan Koleksi Berita Sepakbola")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Artikel Valid", len(df))
    c2.metric("Jumlah Kategori Liga", df["kategori"].nunique())
    c3.metric("Rata-rata Kata (clean_content)", f"{df['clean_content'].str.split().str.len().mean():.1f}")
    st.markdown("#### Distribusi Artikel per Kategori")
    st.bar_chart(df["kategori"].value_counts())
    st.markdown("#### Pratinjau Dataset")
    st.dataframe(df[["doc_id", "title", "kategori", "url"]].head(20), use_container_width=True)
