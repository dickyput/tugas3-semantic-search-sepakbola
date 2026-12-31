"""
ir_core.py - Inti pencarian klasik (BM25, TF-IDF/VSM) + RRF + utilitas evaluasi
Tugas 3 Temu Kembali Informasi Modern - Koleksi Berita Sepakbola
"""
import math
import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def tokenize(text: str):
    if not isinstance(text, str):
        return []
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25Index:
    def __init__(self, doc_ids, texts, k1=1.5, b=0.75):
        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(t) for t in texts]
        self.N = len(self.docs)
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / self.N if self.N else 1.0
        self.tf = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.tf:
            for term in d.keys():
                df[term] += 1
        self.idf = {
            t: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
            for t, n in df.items()
        }

    def search(self, query: str, top_k=None):
        q_tokens = tokenize(query)
        scores = np.zeros(self.N, dtype=float)
        for i in range(self.N):
            dl = self.doc_len[i]
            tf_i = self.tf[i]
            s = 0.0
            for t in q_tokens:
                if t in tf_i:
                    f = tf_i[t]
                    denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                    s += self.idf.get(t, 0.0) * (f * (self.k1 + 1.0)) / denom
            scores[i] = s
        order = np.argsort(scores)[::-1]
        if top_k:
            order = order[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]

class TFIDFIndex:
    def __init__(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform([str(t) for t in texts])

    def search(self, query: str, top_k=None):
        q_vec = self.vectorizer.transform([query.lower()])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        order = np.argsort(scores)[::-1]
        if top_k:
            order = order[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]

def rrf_fuse(rankings, k_rrf=60, top_k=None):
    scores = Counter()
    for rank_list in rankings:
        for rank, (doc_id, _) in enumerate(rank_list, 1):
            scores[doc_id] += 1.0 / (k_rrf + rank)
    sorted_items = scores.most_common(top_k)
    return [(d, float(s)) for d, s in sorted_items]

def evaluate_ranking(ranked_doc_ids, relevant_set, ks=(5, 10)):
    res = {}
    for k in ks:
        top_k = ranked_doc_ids[:k]
        hits = [1 if d in relevant_set else 0 for d in top_k]
        n_hit = sum(hits)
        res[f"P@{k}"] = n_hit / k
        res[f"R@{k}"] = n_hit / len(relevant_set) if relevant_set else 0.0
        # AP@k
        cum = 0.0
        p_sum = 0.0
        for i, h in enumerate(hits, 1):
            if h:
                cum += 1
                p_sum += cum / i
        denom = min(len(relevant_set), k)
        res[f"AP@{k}"] = p_sum / denom if denom > 0 else 0.0
        # NDCG@k
        dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits, 1))
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant_set), k) + 1))
        res[f"NDCG@{k}"] = dcg / idcg if idcg > 0 else 0.0
    # MRR
    mrr = 0.0
    for i, d in enumerate(ranked_doc_ids, 1):
        if d in relevant_set:
            mrr = 1.0 / i
            break
    res["MRR"] = mrr
    return res
