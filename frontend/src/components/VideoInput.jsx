import { useState } from "react";

export default function VideoInput({ onAnalyze, isLoading }) {
    const [url, setUrl] = useState("");

    const handleSubmit = (e) => {
        e.preventDefault();
        if (url.trim()) {
            onAnalyze(url.trim());
        }
    };

    return (
        <div className="video-input-card">
            <div className="card-header">
                <span className="card-icon">📺</span>
                <h2>YouTube Video Analizi</h2>
            </div>
            <p className="card-desc">
                Borsa analiz videosunun URL'sini yapıştırın. Yapay zeka transkripti
                çekip, NLP ile işleyip, finansal özet çıkaracak.
            </p>
            <form onSubmit={handleSubmit} className="input-form">
                <input
                    type="url"
                    placeholder="https://www.youtube.com/watch?v=..."
                    value={url}
                    onChange={(e) => setUrl(e.target.value)}
                    disabled={isLoading}
                    className="url-input"
                />
                <button type="submit" disabled={isLoading || !url.trim()} className="analyze-btn">
                    {isLoading ? (
                        <>
                            <span className="spinner"></span>
                            Analiz Ediliyor...
                        </>
                    ) : (
                        "🔍 Analiz Et"
                    )}
                </button>
            </form>
            {isLoading && (
                <div className="loading-info">
                    <p>⏳ Transkript çekiliyor → NLP uygulanıyor → AI özetliyor...</p>
                    <p className="loading-sub">Bu işlem 15-30 saniye sürebilir.</p>
                </div>
            )}
        </div>
    );
}
