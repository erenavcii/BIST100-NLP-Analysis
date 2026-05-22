# BIST100 YouTube Video Analiz Aracı

YouTube'daki borsa analiz videolarını NLP ve Gemini AI ile analiz eden web uygulaması.

---

## Kurulum

### Gereksinimler

- Python 3.13+
- Node.js 18+
- Gemini API anahtarı ([Google AI Studio](https://aistudio.google.com/))

### Backend

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`.env` dosyası oluştur:
```
GEMINI_API_KEY=buraya_api_keyin
```

### Frontend

```bash
cd frontend
npm install
```

---

## Çalıştırma

İki terminal aç, ikisini de aynı anda çalıştır:

**Terminal 1 — Backend:**
```bash
cd backend
.\venv\Scripts\activate
uvicorn main:app --reload
```
API: `http://localhost:8000` | Docs: `http://localhost:8000/docs`

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```
Uygulama: `http://localhost:5173`

---

## SVM Modelini Eğitme

Sentiment analizi için yedek SVM modeli gerekli. Yoksa Gemini çevrimdışıyken sentiment `Nötr/5` sabit döner.

```bash
cd backend
.\venv\Scripts\activate
python academic_eval.py
```

Üretilen dosyalar: `backend/models/svm_sentiment.pkl` ve `backend/models/tfidf_vectorizer.pkl`

Backend açılışta bu dosyaların varlığını kontrol eder:
- Varsa: `✅ SVM modeli hazır.`
- Yoksa: `⚠️  SVM modeli bulunamadı — sentiment fallback Nötr/5 dönecek.`

---

## Fallback Mekanizması

Gemini API'ye erişilemediğinde sistem tamamen yerel modellere geçer, kapanmaz.

| Servis | Gemini çalışıyor | Gemini çevrimdışı |
|--------|-----------------|-------------------|
| Özet | Gemini raporu | TextRank (yerel, extractive) |
| Sentiment | Gemini analizi | SVM modeli (yerel .pkl) |
| Chat Q&A | Gemini yanıtı | Hata mesajı döner |

Frontend'de yedek modda sarı bir `⚠️ Yedek mod` badge'i görünür.

---

## Fallback'i Test Etme

### TextRank ve SVM fallback'ini zorla

1. `backend/.env` dosyasında API key'i geçersiz yap:
   ```
   GEMINI_API_KEY=invalid_key_test
   ```
2. Backend'i yeniden başlat
3. Bir video analiz et
4. Özet panelinde `[Yedek mod: TextRank]` prefix'i ve sarı badge görünür
5. Sentiment panelinde `Gemini kullanilamadi — SVM modeli kullanildi` açıklaması ve badge görünür

### SVM startup uyarısını tetikle

1. `backend/models/` altındaki `.pkl` dosyalarını geçici olarak başka yere taşı
2. Backend'i başlat → konsolda uyarı görünür
3. Dosyaları geri taşı ve tekrar başlat → `✅ SVM modeli hazır.`

### Domain check'i test et

Finansal olmayan bir video URL'si gir (örn. bir spor veya müzik videosu):
- Özet: `⚠️ Bu video finansal analiz içermemektedir.` + kısa açıklama
- Sentiment: `Nötr`, skor `1`, açıklamada finansal içerik olmadığı belirtilir

---

## API Endpoint'leri

### `POST /api/analyze`
```json
{ "url": "https://www.youtube.com/watch?v=..." }
```
Transkripti çeker, NLP pipeline'ını uygular, Gemini ile özetler ve analiz eder.

**Response alanları:**
- `summary` — Markdown formatında finansal rapor
- `summary_source` — `"gemini"` veya `"textrank"`
- `sentiment.label` — `"Boga"` | `"Ayi"` | `"Notr"`
- `sentiment.score` — 1-10 güven skoru
- `sentiment.source` — `"gemini"` | `"svm"` | `"error"`
- `entities` — Tespit edilen hisse, endeks, teknik terimler
- `nlp_result` — Token sayıları, lemmatization örnekleri
- `new_term_candidates` — Gazetteer'e eklenebilecek yeni terim adayları

### `POST /api/chat`
```json
{ "video_id": "abc123", "question": "THYAO için hedef fiyat nedir?" }
```
Daha önce analiz edilmiş video hakkında soru sorar. Önce `/api/analyze` çalıştırılmış olmalı.

### `GET /api/health`
API'nin ayakta olup olmadığını kontrol eder.

---

## Proje Yapısı

```
NLP/
├── backend/
│   ├── main.py              # FastAPI uygulaması
│   ├── academic_eval.py     # SVM/RF eğitimi → .pkl üretimi
│   ├── veri_hazirla.py      # Dataset hazırlama
│   ├── data/
│   │   ├── gazetteer.json   # Finansal terimler sözlüğü
│   │   └── stopwords_tr.txt
│   ├── models/
│   │   ├── schemas.py
│   │   ├── svm_sentiment.pkl
│   │   └── tfidf_vectorizer.pkl
│   └── services/
│       ├── gemini_service.py   # Gemini API + fallback mantığı
│       ├── nlp_pipeline.py     # Türkçe NLP pipeline
│       ├── ner.py              # Finansal varlık tanıma
│       ├── textrank.py         # TextRank özetleme + ROUGE
│       └── transcript.py       # YouTube transkript çekme
└── frontend/
    └── src/
        ├── components/
        │   ├── AnalysisResult.jsx
        │   ├── VideoInput.jsx
        │   └── ChatBot.jsx
        └── services/api.js
```

---

## Model Performansı (SVM)

Veri: 1400 satır — HuggingFace `turkish_product_reviews`  
Split: %80 eğitim / %20 test, stratified

| Model | Accuracy | F1 |
|-------|----------|----|
| SVM (LinearSVC) | %78.57 | %78.56 |
| Random Forest | %77.14 | %76.94 |
