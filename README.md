# Semantic Search & Hybrid Search Berita Sepakbola (Tugas 3 IR)

Repositori ini berisi implementasi sistem **Temu Kembali Informasi (Information Retrieval / IR) Modern** pada koleksi artikel berita sepakbola berbahasa Indonesia. Proyek ini membandingkan performa metode pencarian klasik berbasis kata kunci (**BM25** dan **TF-IDF / Vector Space Model**) dengan **Semantic Search** berbasis *embedding* (`intfloat/multilingual-e5-small`) serta **Hybrid Search** menggunakan *Reciprocal Rank Fusion* (RRF).

---

## Tautan Pengumpulan
* **Source Code (GitHub):** https://github.com/dickyput/tugas3-semantic-search-sepakbola
* **Prototipe Web (Streamlit):** `[Tempel link Streamlit Cloud setelah deploy]`
* **Laporan (PDF):** `[Tempel link Google Drive / PDF laporan]`

---

## Latar Belakang & Tujuan
Metode pencarian berbasis pencocokan kata kunci (*lexical matching*) seperti BM25 dan TF-IDF sangat efektif ketika pengguna mengetikkan istilah yang persis sama dengan teks di dalam dokumen. Namun, performanya cenderung menurun ketika kueri berupa kalimat pertanyaan atau parafrasa yang menggunakan sinonim (*vocabulary mismatch*).

Melalui proyek ini, saya:
1. Membangun indeks pencarian klasik (**BM25** dan **TF-IDF**) sebagai *baseline*.
2. Mengimplementasikan **Semantic Search** menggunakan model Transformer multibahasa (`intfloat/multilingual-e5-small`) agar sistem mampu menangkap makna semantik kueri.
3. Menggabungkan keunggulan pencarian leksikal dan semantik melalui **Hybrid Search (RRF)**.
4. Mengevaluasi seluruh metode secara adil menggunakan kueri dan *ground truth* yang sama.
5. Menyediakan antarmuka prototipe interaktif berbasis **Streamlit**.

---

## Deskripsi Dataset & Kueri Uji
Koleksi dokumen berasal dari hasil *crawling* berita sepakbola detikSport:

* **Dataset Mentah (`data/dataset_crawling_ir_sepakbola.csv`):** 105 baris tanpa *missing value*.
* **Dataset Bersih (`data/dataset_preprocessed.csv`):** 100 artikel sepakbola valid setelah menghapus 5 halaman indeks yang hanya berisi teks iklan (*"ADVERTISEMENT SCROLL TO CONTINUE WITH CONTENT"*).
* **Statistik Teks (`clean_content`):**
  * Panjang rata-rata: **184,9 kata/dokumen** (min 117 kata, max 358 kata).
  * Total token: **18.489 token** dengan **2.573 kosakata unik**.
* **Distribusi Kategori Liga:**
  * Liga Inggris: 49 artikel
  * Liga Indonesia: 35 artikel
  * Liga Spanyol: 9 artikel
  * Liga Italia: 6 artikel
  * Liga Jerman: 1 artikel
* **Kueri Evaluasi (`data/queries.csv`):** 15 kueri uji yang terbagi menjadi:
  * **Q1–Q10 (Kata Kunci):** Kueri berbasis entitas dan kata kunci langsung (contoh: `lisandro martinez manchester united kritik`, `persib dewa united imbang comeback`).
  * **Q11–Q15 (Parafrasa / Semantik):** Kueri berbentuk kalimat deskriptif atau sinonim (contoh: `pemain MU dihukum karena mengkritik petinggi klub`, `kiper keturunan akhirnya bangga membela skuad garuda`).

---

## Metode & Konfigurasi Model
1. **BM25 (`ir_core.py`)**
   * Parameter standar: `k1 = 1.5`, `b = 0.75`.
   * Menggunakan kolom `clean_content` yang sudah melalui tahap *preprocessing*.
2. **TF-IDF / Vector Space Model (`ir_core.py`)**
   * Pembobotan term menggunakan `TfidfVectorizer` (`scikit-learn`) dan peringkat dihitung dengan *cosine similarity*.
3. **Semantic Search (`sentence-transformers`)**
   * Model: `intfloat/multilingual-e5-small` (mendukung Bahasa Indonesia dan Inggris dengan ukuran ringan).
   * Menggunakan teks utuh `content` dengan prefix standar E5 (`passage: ` untuk dokumen dan `query: ` untuk kueri) serta normalisasi vektor L2 sehingga *cosine similarity* dapat dihitung langsung melalui *dot product*.
4. **Hybrid Search (Reciprocal Rank Fusion / RRF)**
   * Menggabungkan peringkat dari BM25 dan Semantic Search dengan rumus:
     $$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}, \quad k = 60$$

---

## Evaluasi & Hasil Baseline
Evaluasi dilakukan pada **K = 5** dan **K = 10** menggunakan lima metrik standar IR: **Precision@K (P@K)**, **Recall@K (R@K)**, **Mean Reciprocal Rank (MRR)**, **Average Precision@K (AP@K)**, dan **NDCG@K**.

| Kelompok Kueri | Metode | P@5 | R@5 | MRR | AP@5 | NDCG@5 | P@10 | R@10 | AP@10 | NDCG@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Semua (`Q1–Q15`)** | **BM25** | **0.7467** | **0.5914** | 1.0000 | **0.9011** | **0.9311** | **0.5933** | **0.7813** | **0.8504** | **0.8935** |
| **Semua (`Q1–Q15`)** | TF-IDF | 0.7067 | 0.5700 | 1.0000 | 0.8480 | 0.8948 | 0.5467 | 0.7317 | 0.7794 | 0.8490 |
| **Kata Kunci (`Q1–Q10`)** | **BM25** | **0.8400** | **0.5538** | 1.0000 | **0.9600** | **0.9723** | **0.7200** | **0.8026** | **0.9212** | **0.9431** |
| **Kata Kunci (`Q1–Q10`)** | TF-IDF | 0.7600 | 0.5162 | 1.0000 | 0.8710 | 0.9106 | 0.6400 | 0.7253 | 0.8041 | 0.8724 |
| **Parafrasa (`Q11–Q15`)** | BM25 | 0.5600 | 0.6667 | 1.0000 | 0.7833 | 0.8487 | 0.3400 | 0.7389 | 0.7086 | 0.7942 |
| **Parafrasa (`Q11–Q15`)** | **TF-IDF** | **0.6000** | **0.6778** | 1.0000 | **0.8020** | **0.8631** | **0.3600** | **0.7444** | **0.7302** | **0.8022** |

**Ringkasan Temuan Baseline:**
* Pada kueri berbasis **kata kunci (`Q1–Q10`)**, BM25 unggul cukup jauh atas TF-IDF di hampir seluruh metrik (P@5 **0.8400** vs 0.7600; AP@10 **0.9212** vs 0.8041).
* Pada kueri **parafrasa (`Q11–Q15`)**, performa kedua metode klasik sama-sama mengalami penurunan P@5 dan P@10 karena perbedaan pilihan kata, yang menjadi alasan utama penerapan **Semantic Search** dan **Hybrid Search (RRF)**.
* Rincian skor per kueri tersedia di `outputs/hasil_metrik_per_query.csv`.

---

## Struktur Repositori
```text
.
├── app.py                                  # Aplikasi prototipe interaktif (Streamlit)
├── ir_core.py                              # Implementasi BM25, TF-IDF, RRF, dan metrik evaluasi
├── Tugas3_Semantic_Search_Sepakbola.ipynb  # Notebook eksperimen di Google Colab
├── requirements.txt                        # Daftar pustaka Python
├── README.md                               # Dokumentasi proyek
├── data/
│   ├── dataset_crawling_ir_sepakbola.csv   # Dataset mentah (105 baris)
│   ├── dataset_preprocessed.csv            # Dataset bersih (100 artikel)
│   └── queries.csv                         # 15 kueri uji & ground truth
└── outputs/
    ├── hasil_metrik_rata2_semua.csv        # Rata-rata metrik semua kueri
    ├── hasil_metrik_kata_kunci.csv         # Rata-rata metrik kueri kata kunci
    ├── hasil_metrik_parafrasa.csv          # Rata-rata metrik kueri parafrasa
    ├── hasil_metrik_per_query.csv          # Skor metrik per kueri
    └── visualisasi_metrik.png              # Grafik perbandingan metode
```

---

## Fitur Prototipe Web (`app.py`)
Aplikasi Streamlit terdiri dari tiga tab utama:
1. **Pencarian:** Memungkinkan pengguna menguji kueri bebas atau memilih contoh kueri dengan pilihan metode **BM25**, **TF-IDF**, **Semantic (E5-Small)**, **Hybrid (RRF)**, atau mode **Bandingkan Semua Metode** secara berdampingan. Dilengkapi pengaturan `Top-K`, konstanta RRF `k`, filter kategori liga, dan *highlight* kata kunci pada cuplikan berita.
2. **Evaluasi Metrik:** Menampilkan tabel dan grafik perbandingan skor evaluasi dari folder `outputs/`.
3. **Eksplorasi Dataset:** Menampilkan statistik koleksi dokumen, distribusi artikel per kategori liga, dan pratinjau dataset.

---

## Cara Menjalankan

### 1. Menjalankan Secara Lokal
```bash
git clone [https://github.com/dickyput/tugas3-semantic-search-sepakbola.git](https://github.com/dickyput/tugas3-semantic-search-sepakbola.git)
cd tugas3-semantic-search-sepakbola
pip install -r requirements.txt
streamlit run app.py
```

### 2. Menjalankan Eksperimen di Google Colab
1. Buka `Tugas3_Semantic_Search_Sepakbola.ipynb` di Google Colab.
2. Jalankan sel pertama untuk melakukan `git clone` repositori ini dan menginstal pustaka yang diperlukan.
3. Pilih **Runtime → Run all** untuk mereproduksi indeks, *embedding*, evaluasi metrik, dan grafik perbandingan.

### 3. Deploy ke Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
2. Klik **New app**, pilih repositori `dickyput/tugas3-semantic-search-sepakbola`, branch `main`, dan isi **Main file path** dengan `app.py`.
3. Klik **Deploy**.

---

## Keterbatasan
* Ukuran koleksi dokumen masih terbatas pada 100 artikel berita sepakbola dari satu periode *crawling*, sehingga cakupan topik terbatas pada pertandingan dan isu yang sedang hangat saat pengambilan data.
* Model `intfloat/multilingual-e5-small` memiliki batas panjang token (*max sequence length*), sehingga artikel yang sangat panjang akan terpotong pada bagian akhirnya jika tidak menggunakan *chunking*.
