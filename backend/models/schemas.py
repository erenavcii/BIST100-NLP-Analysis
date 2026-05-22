"""
Pydantic şemaları — Request/Response modelleri.
FastAPI bu modelleri kullanarak otomatik veri doğrulama ve API dokümantasyonu oluşturur.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ──────────────────────────────────────
# Request Modelleri
# ──────────────────────────────────────

class AnalyzeRequest(BaseModel):
    """Video analiz isteği."""
    url: str = Field(..., description="YouTube video URL'si", examples=["https://www.youtube.com/watch?v=abc123"])


class ChatRequest(BaseModel):
    """Q&A sohbet isteği."""
    video_id: str = Field(..., description="Daha önce analiz edilen videonun ID'si")
    question: str = Field(..., description="Kullanıcının sorusu")


# ──────────────────────────────────────
# NLP Sonuç Modelleri
# ──────────────────────────────────────

class NEREntity(BaseModel):
    """Bulunan bir varlık (entity)."""
    entity: str = Field(..., description="Bulunan terim", examples=["THYAO"])
    type: str = Field(..., description="Terim tipi", examples=["HISSE"])
    count: int = Field(default=1, description="Transkriptte kaç kez geçtiği")


class SentimentResult(BaseModel):
    """Duygu analizi sonucu."""
    label: str = Field(..., description="Duyarlılık etiketi: Boğa / Ayı / Nötr")
    score: int = Field(..., description="Güven skoru (1-10)")
    explanation: str = Field(..., description="Kısa açıklama")
    source: str = Field(default="gemini", description="Sonucu üreten motor: gemini | svm | error")


class NLPResult(BaseModel):
    """NLP pipeline sonuçları."""
    original_text: str = Field(..., description="Ham transkript metni")
    cleaned_text: str = Field(..., description="Temizlenmiş metin")
    token_count_original: int = Field(..., description="Orijinal kelime sayısı")
    token_count_cleaned: int = Field(..., description="Temizlenmiş kelime sayısı")
    removed_stopwords_count: int = Field(..., description="Çıkarılan stop-word sayısı")
    lemmatized_samples: list[str] = Field(default=[], description="Örnek lemmatize edilmiş kelimeler")


# ──────────────────────────────────────
# Response Modelleri
# ──────────────────────────────────────

class AnalyzeResponse(BaseModel):
    """Video analiz sonucu."""
    video_id: str
    video_title: str = ""
    nlp_result: NLPResult
    entities: list[NEREntity] = []
    sentiment: Optional[SentimentResult] = None
    summary: str = ""
    summary_source: str = Field(default="gemini", description="Özeti üreten motor: gemini | textrank")
    new_term_candidates: list[str] = Field(default=[], description="Gazetteer'e eklenmesi önerilen yeni terimler")


class ChatResponse(BaseModel):
    """Q&A cevabı."""
    answer: str
    video_id: str
