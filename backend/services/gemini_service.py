"""
Gemini AI Servisi (Görüntülenen Modele Özel Versiyon)
---------------------------------------------------
Google Gemini API entegrasyonu (v1beta REST API kullanarak):
- Finansal özet oluşturma
- Sentiment analizi
- Soru-Cevap (Q&A)

Kritik: Bu proje için yapılan testlerde 'gemini-1.5-flash' yerine 
'gemini-2.5-flash' modelinin yanıt verdiği tespit edilmiştir.
"""

import os
import re
import math
import json
import urllib.request
import urllib.error
import time
import joblib
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv
from .textrank import summarize as textrank_summarize

# .env dosyasından API key yükle
load_dotenv(override=True)
API_KEY = os.getenv("GEMINI_API_KEY")

# Testlerde başarı veren v1beta ve gemini-2.5-flash ikilisini kullanıyoruz
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MODEL = "gemini-2.5-flash"


_RETRY_CODES = {429, 503}
_MAX_ATTEMPTS = 3
_RETRY_DELAY  = 2

# ── SVM fallback ──────────────────────────────────────────────
_MODELS_DIR = Path(__file__).parent.parent / "models"
_svm_model  = None
_tfidf_vec  = None

_LABEL_MAP = {"Pozitif": "Boga", "Negatif": "Ayi", "Notr": "Notr"}


def _load_svm():
    """SVM modeli ve vectorizer'ı ilk kullanımda yükler, sonra cache'den döner."""
    global _svm_model, _tfidf_vec
    if _svm_model is not None:
        return _svm_model, _tfidf_vec
    vec_path   = _MODELS_DIR / "tfidf_vectorizer.pkl"
    model_path = _MODELS_DIR / "svm_sentiment.pkl"
    if not vec_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "SVM model dosyalari bulunamadi. "
            "Once 'python academic_eval.py' calistirin."
        )
    _tfidf_vec  = joblib.load(vec_path)
    _svm_model  = joblib.load(model_path)
    return _svm_model, _tfidf_vec


def _svm_sentiment(text: str) -> dict:
    """SVM ile sentiment tahmini yapar. Gemini erişilemez olduğunda fallback."""
    from .nlp_pipeline import process_text
    model, vec = _load_svm()
    cleaned = process_text(text)["cleaned_text"]
    X = vec.transform([cleaned])
    label_raw = model.predict(X)[0]
    label = _LABEL_MAP.get(label_raw, "Notr")

    # decision_function: 3 sınıf → shape (1, 3), kazanan sınıfın margin'i
    margins = model.decision_function(X)[0]          # ndarray, shape (n_classes,)
    winning_margin = float(margins.max())
    # Sigmoid ile 1-10 aralığına normalize et
    sig = 1 / (1 + math.exp(-winning_margin))
    score = max(1, min(10, round(sig * 9 + 1)))

    return {
        "label": label,
        "score": score,
        "explanation": f"Gemini kullanilamadi — SVM modeli kullanildi (guven: {score}/10).",
        "source": "svm",
    }


def _extract_summary(raw_text: str, n: int = 5) -> str:
    """
    Cümleleri TF-IDF cosine benzerliğiyle skorlar,
    en yüksek n cümleyi orijinal sırasıyla birleştirip döndürür.
    Ham metin (noktalama korunmuş) üzerinde çalışır.
    """
    sentences = re.split(r'(?<=[.!?])\s+', raw_text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if len(sentences) <= n:
        return " ".join(sentences) if sentences else raw_text

    def tokenize(s: str) -> list:
        return re.findall(r'[a-zA-ZçğıöşüÇĞİÖŞÜ]{2,}', s.lower())

    # TF vektörler
    tf_list = []
    for sent in sentences:
        tokens = tokenize(sent)
        counts: dict = defaultdict(float)
        for t in tokens:
            counts[t] += 1
        total = sum(counts.values()) or 1
        tf_list.append({k: v / total for k, v in counts.items()})

    # IDF (tüm cümlelerde geçen kelimeler bilgi taşımaz → log bölme)
    N = len(sentences)
    df: dict = defaultdict(int)
    for tf in tf_list:
        for w in tf:
            df[w] += 1
    idf = {w: math.log(N / cnt) for w, cnt in df.items() if cnt < N}

    tfidf = [
        {w: tv * idf.get(w, 0.0) for w, tv in tf.items()}
        for tf in tf_list
    ]

    def cosine(v1: dict, v2: dict) -> float:
        common = set(v1) & set(v2)
        if not common:
            return 0.0
        dot = sum(v1[k] * v2[k] for k in common)
        n1 = math.sqrt(sum(x * x for x in v1.values()))
        n2 = math.sqrt(sum(x * x for x in v2.values()))
        return dot / (n1 * n2 + 1e-9)

    # Her cümlenin skoru = diğer tüm cümlelerle cosine benzerlik toplamı
    scored = [
        (i, sum(cosine(tfidf[i], tfidf[j]) for j in range(N) if j != i))
        for i in range(N)
    ]

    # En yüksek n skoru orijinal sırasına göre dizip birleştir
    top_indices = sorted(
        i for i, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:n]
    )
    return " ".join(sentences[i] for i in top_indices)


def _call_gemini(prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
    """Gemini API'ye REST çağrısı yapar. 503/429'da 3 kez, 2 saniye aralıkla yeniden dener."""
    url = f"{BASE_URL}/models/{MODEL}:generateContent?key={API_KEY}"

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    data = json.dumps(payload).encode("utf-8")

    last_error: Exception | None = None

    for attempt in range(_MAX_ATTEMPTS):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
                candidates = result.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        content = parts[0].get("text", "")
                        if content:
                            return content
                return "API yanıt verdi ancak metin oluşturulamadı."

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            if e.code in _RETRY_CODES and attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_RETRY_DELAY)
                last_error = e
                continue
            try:
                msg = json.loads(error_body).get("error", {}).get("message", str(e))
            except Exception:
                msg = error_body[:200]
            raise RuntimeError(f"API Hatası ({e.code}): {msg}")

        except Exception as e:
            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_RETRY_DELAY)
                last_error = e
                continue
            raise RuntimeError(f"Bağlantı Hatası: {str(e)}")

    raise RuntimeError(f"API {_MAX_ATTEMPTS} denemede yanıt vermedi: {last_error}")


async def generate_summary(cleaned_text: str, entities: list[dict], raw_text: str = "") -> tuple[str, str]:
    source = raw_text if raw_text else cleaned_text

    hisse_listesi = ", ".join(
        f"**{e['entity']}**" for e in entities if e.get("type") in ("Hisse", "Endeks")
    ) or "Tespit edilemedi"
    diger_terimler = ", ".join(
        e["entity"] for e in entities
        if e.get("type") not in ("Hisse", "Endeks")
    )[:300]

    prompt = f"""Sen Türkiye sermaye piyasalarında uzman bir finansal analistsin.

Senden iki şeyden birini yapmanı istiyorum — hangi durumda ne yapacağını aşağıda belirtiyorum. Bu talimatları ASLA çıktıya yansıtma; sadece sonucu yaz.

DURUM A — Transkript borsa, hisse senedi, endeks, yatırım, teknik analiz veya finans ile ilgili DEĞİLSE (spor, müzik, eğlence, oyun vb.):
Yalnızca şu iki satırı yaz ve dur (başka hiçbir şey ekleme):
⚠️ Bu video finansal analiz içermemektedir.
[Videonun ne hakkında olduğunu 1-2 cümleyle açıkla.]

DURUM B — Transkript finansal/borsa içeriği İÇERİYORSA:
Aşağıdaki kurallara uyarak profesyonel bir finansal analiz raporu üret.

Kurallar (çıktıya yansıtma):
- Her başlık altına YALNIZCA transkriptten doğrudan çıkan somut bulgular yaz.
- Jenerik, doldurucu cümle YASAK.
- Transkriptte geçen tüm fiyat seviyeleri, yüzdeler ve hedef değerleri **kalın** yaz.
- Bir başlıkta transkriptte bilgi yoksa: *"Transkriptte bu konuya dair spesifik bilgi yer almamaktadır."*
- Minimum 500 kelime. Ekstra açıklama veya özür ekleme.

Tespit Edilen Hisseler/Endeksler: {hisse_listesi}
Diğer Finansal Terimler: {diger_terimler}

Rapor formatı (DURUM B için — bu başlıkları aynen kullan, üstüne hiçbir şey ekleme):

## 📌 1. Videonun Ana Tezi
*(Konuşmacının temel iddiası veya tavsiyesi nedir? 3-5 cümleyle özetle.)*

## 📊 2. İncelenen Hisseler ve Sektörler
*(Her enstrüman için ayrı madde. Hedef fiyat, gerekçe, zaman ufku varsa mutlaka ekle.)*

## 📉 3. Teknik Analiz Bulguları
*(Destek/direnç seviyeleri sayısal olarak. Kullanılan indikatörler: RSI, MACD, hareketli ortalamalar, formasyonlar.)*
- **Destek seviyeleri:** ...
- **Direnç seviyeleri:** ...
- **İndikatör sinyalleri:** ...
- **Formasyonlar:** ...

## 🌍 4. Makroekonomik ve Habersel Bağlam
*(Faiz kararları, enflasyon verileri, döviz hareketleri, jeopolitik gelişmeler, şirket haberleri — transkriptte geçen her şey.)*

## ⚠️ 5. Riskler ve Fırsatlar
**Riskler:**
- ...

**Fırsatlar:**
- ...

## 🎯 6. Konuşmacının Yatırımcıya Mesajı
*(Konuşmacının önerdiği yaklaşım, uyarılar, dikkat edilmesi gerekenler — doğrudan transkriptten alıntılayarak.)*

---
*Bu rapor yalnızca bilgilendirme amaçlıdır; yatırım tavsiyesi niteliği taşımaz.*

TRANSKRIPT:
{source[:12000]}"""

    try:
        return _call_gemini(prompt, temperature=0.3, max_tokens=4096), "gemini"
    except Exception:
        fallback = textrank_summarize(source)
        bullets = "\n".join(
            f"- {s.strip()}"
            for s in re.split(r'(?<=[.!?])\s+', fallback)
            if s.strip()
        )
        return f"**[Yedek mod: TextRank — Anahtar Cümleler]**\n\n{bullets}", "textrank"


async def analyze_sentiment(cleaned_text: str) -> dict:
    prompt = f"""Aşağıdaki transkriptin piyasa duyarlılığını analiz et.

Transkript borsa, hisse senedi, endeks, yatırım veya finans ile ilgili DEĞİLSE şu JSON'u döndür:
{{"label": "Notr", "score": 1, "explanation": "Bu video finansal analiz içermemektedir."}}

Finansal içerik varsa piyasa duyarlılığını analiz edip şu formatta döndür:
{{"label": "Boga" veya "Ayi" veya "Notr", "score": 1-10, "explanation": "Kisa aciklama"}}

Yalnızca geçerli bir JSON nesnesi döndür, başka hiçbir şey yazma.

Transkript:
{cleaned_text[:6000]}"""
    try:
        resp = _call_gemini(prompt)
        # Gemini bazen JSON'u markdown kod bloğuna veya açıklama metnine sarar;
        # regex ile ilk JSON nesnesini yakala
        match = re.search(r'\{[^{}]+\}', resp, re.DOTALL)
        if not match:
            raise ValueError(f"Yanıtta JSON bulunamadı: {resp[:200]}")
        data = json.loads(match.group())
        label = data.get("label", "Notr")
        # Türkçe karakterli varyantları normalize et
        label_map = {
            "boğa": "Boga", "boga": "Boga",
            "ayı": "Ayi",   "ayi":  "Ayi",
            "nötr": "Notr", "notr": "Notr",
        }
        label = label_map.get(label.lower(), label)
        return {
            "label": label,
            "score": int(data.get("score", 5)),
            "explanation": data.get("explanation", "Analiz tamamlandi."),
            "source": "gemini",
        }
    except Exception as gemini_exc:
        print(f"[sentiment] Gemini basarisiz, SVM'e dusuldu. Sebep: {gemini_exc}")
        try:
            return _svm_sentiment(cleaned_text)
        except Exception as svm_exc:
            return {"label": "Notr", "score": 5, "explanation": f"Duyarlilik analizi yapilamadi: {svm_exc}", "source": "error"}


async def chat_with_video(cleaned_text: str, question: str) -> str:
    prompt = f"""Videodaki bilgilere göre soruyu yanıtla. Yatırım tavsiyesi vermediğini belirt.
Soru: {question}

Transkript:
{cleaned_text[:8000]}"""
    try:
        return _call_gemini(prompt)
    except Exception as e:
        return f"Sohbet hatası: {str(e)}"
