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
# 6. HERO BANNER (HEADER WEBSITE)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">⚽ BolaSearch — Semantic News Engine</div>
        <div class="hero-sub">
            Temukan berita sepakbola lebih cepat dan akurat menggunakan pencarian klasik
            (BM25 &amp; TF-IDF), Semantic Search berbasis Transformer, dan Hybrid Search (RRF).
        </div>
        <div class="hero-pills">
            <span class="hero-pill">📰 {len(df)} Artikel Terindeks</span>
            <span class="hero-pill">🏆 {df['kategori'].nunique()} Kategori Liga</span>
            <span class="hero-pill">🤖 Multilingual-E5-Small</span>
            <span class="hero-pill">⚡ Hybrid RRF</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 7. FUNGSI PENCARIAN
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
# 8. NAVIGASI TAB UTAMA
# ---------------------------------------------------------------------------
tab_search, tab_eval, tab_data = st.tabs(
    ["🔎 Pencarian Berita", "📊 Evaluasi Metrik IR", "📁 Eksplorasi Koleksi"]
)

# --- TAB 1: PENCARIAN ---
with tab_search:
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = "pemain MU dihukum karena mengkritik petinggi klub"

    # Baris Pencarian Utama
    col_in, col_btn = st.columns([5, 1])
    with col_in:
        query = st.text_input(
            "Cari berita sepakbola:",
            key="query_input",
            label_visibility="collapsed",
            placeholder="Ketik kata kunci atau kalimat pertanyaan (contoh: kiper keturunan bangga bela timnas)...",
        )
    with col_btn:
        search_clicked = st.button("Cari 🔎", type="primary", use_container_width=True)

    # Tombol Rekomendasi Kueri Cepat
    st.caption("Coba kueri populer:")
    contoh_list = [
        "pemain MU dihukum karena mengkritik petinggi klub",
        "pelanggaran keras gelandang liverpool diusir wasit",
        "insiden pelemparan bus pemain muda persib",
        "vinicius kartu merah diskors el clasico",
    ]
    chip_cols = st.columns(len(contoh_list))
    for i, contoh in enumerate(contoh_list):
        if chip_cols[i].button(f"✨ {contoh[:28]}...", key=f"chip_{i}", use_container_width=True):
            st.session_state["query_input"] = contoh
            st.rerun()

    st.markdown("---")

    if query.strip():
        if method == "Bandingkan Semua Metode":
            st.subheader(f"Perbandingan Top-{top_k} Metode untuk: *\"{query}\"*")
            cols = st.columns(2)
            all_methods = [
                "BM25",
                "TF-IDF (VSM)",
                "Semantic (E5-Small)",
                "Hybrid (BM25 + Semantic RRF)",
            ]
            for idx, m in enumerate(all_methods):
                with cols[idx % 2]:
                    st.markdown(f"#### {m}")
                    with st.spinner(f"Menjalankan {m}..."):
                        res = run_search(m, query, top_k, k_rrf)
                    for rank, (doc_id, score) in enumerate(res, 1):
                        info = doc_map[doc_id]
                        st.markdown(
                            f"""
                            <div class="news-card" style="padding:0.9rem 1rem;">
                                <div class="card-header">
                                    <div class="card-title" style="font-size:0.98rem;">
                                        <a href="{info['url']}" target="_blank">{rank}. {info['title']}</a>
                                    </div>
                                    <span class="badge-score">{score:.4f}</span>
                                </div>
                                <div class="badge-row" style="margin-bottom:0;">
                                    <span class="badge-rank">{doc_id}</span>
                                    <span class="badge-league">{info['kategori']}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            with st.spinner(f"Mencari berita terbaik dengan {method}..."):
                results = run_search(method, query, top_k, k_rrf)

            st.markdown(f"Menampilkan **{len(results)} hasil teratas** menggunakan metode **{method}**")
            if not results:
                st.info("Tidak ada berita yang cocok dengan filter kategori liga saat ini.")

            for rank, (doc_id, score) in enumerate(results, 1):
                info = doc_map[doc_id]
                snippet_html = highlight_html(info["content"], query)
                crawl_date = str(info.get("crawl_date", ""))[:10]
                st.markdown(
                    f"""
                    <div class="news-card">
                        <div class="card-header">
                            <div class="card-title">
                                <a href="{info['url']}" target="_blank">{info['title']}</a>
                            </div>
                            <span class="badge-score">Skor: {score:.4f}</span>
                        </div>
                        <div class="badge-row">
                            <span class="badge-rank">#{rank} • {doc_id}</span>
                            <span class="badge-league">{info['kategori']}</span>
                            <span style="opacity:0.65;">📅 {crawl_date}</span>
                        </div>
                        <div class="card-snippet">{snippet_html}</div>
                        <a class="card-link" href="{info['url']}" target="_blank">Baca artikel selengkapnya ↗</a>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# --- TAB 2: EVALUASI METRIK ---
with tab_eval:
    st.subheader("Performa Sistem Information Retrieval (Q1–Q15)")
    tables = load_eval_tables(str(OUT_DIR))
    if not tables:
        st.info("File hasil evaluasi di folder `outputs/` belum ditemukan.")
    else:
        if "all" in tables:
            st.markdown("#### Ringkasan Rata-rata Semua Kueri (Q1–Q15)")
            st.dataframe(tables["all"], use_container_width=True, hide_index=True)
            chart_df = tables["all"].set_index("metode")
            cols_plot = [c for c in ["P@5", "R@5", "MRR", "AP@10", "NDCG@10"] if c in chart_df.columns]
            if cols_plot:
                st.bar_chart(chart_df[cols_plot])

        c1, c2 = st.columns(2)
        with c1:
            if "kw" in tables:
                st.markdown("#### Kueri Kata Kunci (Q1–Q10)")
                st.dataframe(tables["kw"], use_container_width=True, hide_index=True)
        with c2:
            if "pf" in tables:
                st.markdown("#### Kueri Parafrasa / Semantik (Q11–Q15)")
                st.dataframe(tables["pf"], use_container_width=True, hide_index=True)

        if "pq" in tables:
            with st.expander("Lihat rincian skor per kueri (Q1–Q15)"):
                st.dataframe(tables["pq"], use_container_width=True, hide_index=True)

# --- TAB 3: EKSPLORASI DATASET ---
with tab_data:
    st.subheader("Statistik & Daftar Koleksi Berita")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Artikel Valid", len(df))
    m2.metric("Jumlah Kategori Liga", df["kategori"].nunique())
    avg_words = df["clean_content"].str.split().str.len().mean()
    m3.metric("Rata-rata Kata/Artikel", f"{avg_words:.1f}")

    st.markdown("#### Distribusi Artikel per Kategori Liga")
    st.bar_chart(df["kategori"].value_counts())

    st.markdown("#### Jelajahi Artikel")
    filter_judul = st.text_input("Filter judul berita:", placeholder="Ketik kata kunci judul...")
    view_df = df[["doc_id", "title", "kategori", "url"]]
    if filter_judul.strip():
        view_df = view_df[view_df["title"].str.contains(filter_judul, case=False, na=False)]
    st.dataframe(view_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 9. FOOTER
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="custom-footer">
        ⚽ <strong>BolaSearch</strong> • Tugas 3 Temu Kembali Informasi Modern • Dibangun dengan Streamlit &amp; Sentence-Transformers
    </div>
    """,
    unsafe_allow_html=True,
)
