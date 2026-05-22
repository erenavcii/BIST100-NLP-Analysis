"""
BIST100 YouTube Video Analiz API'si
====================================
NLP Dersi Projesi — FastAPI Backend

Bu API, YouTube'daki borsa analiz videolarının URL'lerini alır,
transkriptlerini çeker, NLP ile işler ve Gemini AI ile analiz eder.
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models.schemas import (
    AnalyzeRequest, AnalyzeResponse,
    ChatRequest, ChatResponse,
    NLPResult, NEREntity, SentimentResult
)
from services.transcript import extract_video_id, get_transcript
from services.nlp_pipeline import process_text
from services.ner import find_entities, find_new_term_candidates
from services.gemini_service import generate_summary, analyze_sentiment, chat_with_video

# Startup SVM kontrolü
_MODELS_DIR = Path(__file__).parent / "models"
if not (_MODELS_DIR / "tfidf_vectorizer.pkl").exists() or not (_MODELS_DIR / "svm_sentiment.pkl").exists():
    print("\n⚠️  SVM modeli bulunamadı — sentiment fallback Nötr/5 dönecek. 'python academic_eval.py' çalıştırın.\n")
else:
    print("✅ SVM modeli hazır.")

# ──────────────────────────────────────
# FastAPI uygulaması
# ──────────────────────────────────────
app = FastAPI(
    title="BIST100 Video Analiz API",
    description="YouTube borsa analiz videolarını NLP ve Gemini AI ile analiz eden API",
    version="1.0.0"
)

# CORS — React frontend'in backend'e erişebilmesi için
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────
# Analiz edilen videoların cache'i (bellek içi)
# ──────────────────────────────────────
video_cache: dict = {}


# ──────────────────────────────────────
# Endpoint'ler
# ──────────────────────────────────────

@app.get("/api/health")
async def health_check():
    """Sağlık kontrolü — API'nin çalışıp çalışmadığını kontrol eder."""
    return {"status": "ok", "message": "BIST100 Video Analiz API çalışıyor!"}


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_video(request: AnalyzeRequest):
    """
    Ana analiz endpoint'i.
    
    1. YouTube URL'sinden video ID çıkar
    2. Transkripti çek
    3. NLP pipeline uygula (normalization, lemmatization, stop-word removal)
    4. NER ile finansal varlıkları bul
    5. Gemini ile özetle ve sentiment analizi yap
    """
    try:
        # 1. Video ID çıkar
        video_id = extract_video_id(request.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    try:
        # 2. Transkript çek
        transcript_data = get_transcript(video_id)
        raw_text = transcript_data["text"]
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # 3. NLP Pipeline uygula
    nlp_result = process_text(raw_text)
    
    # 4. NER — Varlık tanıma (ham metin üzerinde, daha doğru sonuç için)
    entities = find_entities(raw_text)
    
    # 5. Yeni terim adayları
    new_candidates = find_new_term_candidates(raw_text)
    
    # 6. Gemini AI — Özetleme ve Sentiment
    summary, summary_source = await generate_summary(nlp_result["cleaned_text"], entities, raw_text=raw_text)
    sentiment = await analyze_sentiment(nlp_result["cleaned_text"])

    # Video verisini cache'e kaydet (Q&A için)
    video_cache[video_id] = {
        "cleaned_text": nlp_result["cleaned_text"],
        "raw_text": raw_text
    }

    # Response oluştur
    return AnalyzeResponse(
        video_id=video_id,
        video_title=f"Video: {video_id}",
        nlp_result=NLPResult(**nlp_result),
        entities=[NEREntity(**e) for e in entities],
        sentiment=SentimentResult(**sentiment),
        summary=summary,
        summary_source=summary_source,
        new_term_candidates=new_candidates
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Q&A endpoint'i — Daha önce analiz edilen video hakkında soru sor.
    """
    # Video daha önce analiz edilmiş mi kontrol et
    if request.video_id not in video_cache:
        raise HTTPException(
            status_code=404,
            detail="Bu video henüz analiz edilmemiş. Önce /api/analyze ile analiz edin."
        )
    
    cached = video_cache[request.video_id]
    
    # Gemini ile yanıtla
    answer = await chat_with_video(cached["cleaned_text"], request.question)
    
    return ChatResponse(
        answer=answer,
        video_id=request.video_id
    )
