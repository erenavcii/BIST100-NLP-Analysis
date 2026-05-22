"""
TextRank Extractive Summarizer (Turk'ce)
=========================================
Akademik karsilastirma: TextRank vs Gemini AI ozetleme
Metrik: ROUGE-1, ROUGE-2, ROUGE-L
"""

import re
import math
from collections import defaultdict


# ─────────────────────────────────────────────────────────
# Temel NLP yardimcilari
# ─────────────────────────────────────────────────────────

STOPWORDS = {
    "ve", "ile", "bir", "bu", "da", "de", "ki", "mi", "mu", "ama",
    "ancak", "fakat", "gibi", "icin", "ise", "olan", "olarak", "daha",
    "cok", "ne", "en", "her", "ben", "sen", "o", "biz", "siz", "onlar",
    "var", "yok", "bu", "su", "o", "ama", "hem", "ya", "veya", "ya da",
    "eger", "bile", "sadece", "bile", "kadar", "gore", "beri", "sonra",
    "once", "uzerinde", "altinda", "tarafindan", "hakkinda", "karsi",
    "icerisinde", "arasinda", "boyunca", "sebebiyle", "dolayisiyla",
}


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\u00c0-\u024f\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> list[str]:
    words = _normalize(text).split()
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def _split_sentences(text: str) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 15]
    return sents


# ─────────────────────────────────────────────────────────
# TF-IDF benzeri cosine benzerlik
# ─────────────────────────────────────────────────────────

def _tfidf_vectors(sentences: list[str]) -> list[dict]:
    """Her cumle icin TF sozlugu olustur."""
    vectors = []
    for sent in sentences:
        tokens = _tokenize(sent)
        tf: dict[str, float] = defaultdict(float)
        for tok in tokens:
            tf[tok] += 1.0
        total = sum(tf.values()) or 1
        vectors.append({k: v / total for k, v in tf.items()})
    return vectors


def _cosine(v1: dict, v2: dict) -> float:
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot = sum(v1[k] * v2[k] for k in common)
    n1  = math.sqrt(sum(x * x for x in v1.values()))
    n2  = math.sqrt(sum(x * x for x in v2.values()))
    return dot / (n1 * n2 + 1e-9)


# ─────────────────────────────────────────────────────────
# TextRank
# ─────────────────────────────────────────────────────────

def _build_graph(vectors: list[dict]) -> list[list[float]]:
    n = len(vectors)
    graph = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sim = _cosine(vectors[i], vectors[j])
            graph[i][j] = sim
            graph[j][i] = sim
    return graph


def _pagerank(graph: list[list[float]], damping: float = 0.85, iters: int = 30) -> list[float]:
    n = len(graph)
    scores = [1.0 / n] * n
    for _ in range(iters):
        new_scores = [(1 - damping) / n] * n
        for i in range(n):
            total_out = sum(graph[i]) or 1e-9
            for j in range(n):
                if graph[i][j] > 0:
                    new_scores[j] += damping * scores[i] * graph[i][j] / total_out
        scores = new_scores
    return scores


def summarize(text: str, ratio: float = 0.3, max_sentences: int = 5) -> str:
    """
    TextRank ile extractive ozet olustur.
    ratio: metin uzunlugunun kac yuzdesi ozet olacak
    max_sentences: maksimum cumle sayisi
    """
    sentences = _split_sentences(text)
    if len(sentences) <= 3:
        return text

    vectors = _tfidf_vectors(sentences)
    graph   = _build_graph(vectors)
    scores  = _pagerank(graph)

    n_select = max(1, min(max_sentences, int(len(sentences) * ratio)))
    ranked   = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    selected = sorted(ranked[:n_select])  # Orijinal sira koru

    return " ".join(sentences[i] for i in selected)


# ─────────────────────────────────────────────────────────
# ROUGE metrikleri
# ─────────────────────────────────────────────────────────

def _ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def rouge_n(hypothesis: str, reference: str, n: int) -> dict[str, float]:
    """ROUGE-N hesapla."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)

    hyp_ngrams = _ngrams(hyp_tokens, n)
    ref_ngrams = _ngrams(ref_tokens, n)

    if not ref_ngrams or not hyp_ngrams:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    ref_count  = defaultdict(int)
    for ng in ref_ngrams:
        ref_count[ng] += 1

    matches = 0
    for ng in hyp_ngrams:
        if ref_count[ng] > 0:
            matches += 1
            ref_count[ng] -= 1

    precision = matches / len(hyp_ngrams)
    recall    = matches / len(ref_ngrams)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l(hypothesis: str, reference: str) -> dict[str, float]:
    """ROUGE-L (LCS tabanli) hesapla."""
    hyp = _tokenize(hypothesis)
    ref = _tokenize(reference)

    if not hyp or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # LCS uzunlugu (DP)
    m, n = len(hyp), len(ref)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if hyp[i - 1] == ref[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[m][n]
    precision = lcs / m
    recall    = lcs / n
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def compute_rouge(hypothesis: str, reference: str) -> dict[str, dict]:
    """ROUGE-1, ROUGE-2, ROUGE-L hesapla."""
    return {
        "rouge1": rouge_n(hypothesis, reference, 1),
        "rouge2": rouge_n(hypothesis, reference, 2),
        "rougeL": rouge_l(hypothesis, reference),
    }
