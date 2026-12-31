# Tugas 3 – Temu Kembali Informasi Modern: Semantic Search Berita Sepakbola

Repositori ini berisi implementasi **Information Retrieval** berbasis *keyword matching* (BM25 & TF-IDF/VSM) dibandingkan dengan *Semantic Search* (`intfloat/multilingual-e5-small`) dan *Hybrid Search* (Reciprocal Rank Fusion / RRF) pada koleksi **100 artikel berita sepakbola**.

## Struktur Repositori
```text
├── Tugas3_Semantic_Search_Sepakbola.ipynb  # Notebook eksperimen lengkap
├── ir_core.py                              # Modul BM25, TF-IDF, RRF, dan metrik evaluasi
├── app.py                                  # Prototipe interaktif Streamlit
├── requirements.txt                        # Daftar pustaka Python
├── data/
│   ├── dataset_crawling_ir_sepakbola.csv   # Dataset mentah (105 baris)
│   ├── dataset_preprocessed.csv            # Dataset bersih (100 artikel)
│   └── queries.csv                         # 15 kueri uji (10 kata-kunci + 5 parafrasa)
└── outputs/
    ├── hasil_metrik_rata2_semua.csv        # Rata-rata metrik semua kueri
    ├── hasil_metrik_per_query.csv          # Skor metrik per kueri
    └── visualisasi_metrik.png              # Grafik perbandingan metode
```

## Cara Menjalankan Prototipe (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Metode Evaluasi
* **K = 5 & K = 10**
* **Metrik:** Precision@K, Recall@K, MRR, MAP@K, NDCG@K
