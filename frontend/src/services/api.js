const API_BASE = "http://localhost:8000/api";

/**
 * Video analizi yap — URL gönder, NLP + NER + AI sonuçlarını al.
 */
export async function analyzeVideo(url) {
    const response = await fetch(`${API_BASE}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || "Analiz sırasında hata oluştu");
    }

    return response.json();
}

/**
 * Video hakkında soru sor — Q&A chatbot.
 */
export async function chatWithVideo(videoId, question) {
    const response = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video_id: videoId, question }),
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || "Soru yanıtlanırken hata oluştu");
    }

    return response.json();
}
