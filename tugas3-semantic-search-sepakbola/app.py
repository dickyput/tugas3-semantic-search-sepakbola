"""
app.py - Prototipe Interaktif Semantic Search & Hybrid Search (Streamlit)
Tugas 3 Temu Kembali Informasi Modern - Koleksi Berita Sepakbola
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from ir_core import BM25Index, TFIDFIndex, rrf_fuse

st.set_page_config(
    page_title="Semantic Search Sepakbola",
    page_icon="⚽",
    layout="wide"
)

DATA_PATH = Path("data/dataset_preprocessed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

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
def build_semantic_embeddings(_model, texts, prefix="passage: "):
    return _model.encode([prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False)

st.title("⚽ Semantic Search & Hybrid Search Berita Sepakbola")
st.caption("Perbandingan BM25, TF-IDF/VSM, Semantic Search (Multilingual-E5-Small), dan Hybrid (RRF)")

df = load_data()
bm25, tfidf = build_classic_indexes(df)
doc_map = df.set_index("doc_id").to_dict("index")

with st.sidebar:
    st.header("Pengaturan Pencarian")
    method = st.selectbox(
        "Pilih Metode",
        ["BM25", "TF-IDF (VSM)", "Semantic (E5-Small)", "Hybrid (BM25 + Semantic RRF)"]
    )
    top_k = st.slider("Jumlah Hasil (Top-K)", min_value=3, max_value=15, value=5)
    k_rrf = st.number_input("Konstanta RRF (k)", min_value=10, max_value=100, value=60, step=10)
    st.markdown("---")
    st.write(f"**Jumlah Dokumen:** {len(df)} artikel sepakbola")

query = st.text_input("Masukkan kueri pencarian (kata kunci atau kalimat pertanyaan):", "pemain MU dihukum karena mengkritik petinggi klub")

if st.button("Cari", type="primary") or query:
    if method == "BM25":
        results = bm25.search(query, top_k=top_k)
    elif method == "TF-IDF (VSM)":
        results = tfidf.search(query, top_k=top_k)
    else:
        with st.spinner("Memuat model embedding Multilingual-E5-Small..."):
            model = load_semantic_model()
            doc_emb = build_semantic_embeddings(model, df["content"].tolist())
            q_emb = model.encode(["query: " + query], normalize_embeddings=True)[0]
            scores = doc_emb @ q_emb
            order = np.argsort(scores)[::-1]
            sem_res = [(df.iloc[i]["doc_id"], float(scores[i])) for i in order]
        if method == "Semantic (E5-Small)":
            results = sem_res[:top_k]
        else:
            bm25_res = bm25.search(query)
            results = rrf_fuse([bm25_res, sem_res], k_rrf=k_rrf, top_k=top_k)

    st.subheader(f"Top-{top_k} Hasil Pencarian ({method})")
    for rank, (doc_id, score) in enumerate(results, 1):
        info = doc_map[doc_id]
        with st.expander(f"#{rank} [{doc_id}] {info['title']} — Skor: {score:.4f}", expanded=(rank <= 3)):
            st.write(info["content"][:500] + "...")
            st.markdown(f"[Baca artikel asli]({info['url']})")
