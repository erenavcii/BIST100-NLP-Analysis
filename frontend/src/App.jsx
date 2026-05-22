import { useState } from "react";
import VideoInput from "./components/VideoInput";
import AnalysisResult from "./components/AnalysisResult";
import ChatBot from "./components/ChatBot";
import { analyzeVideo, chatWithVideo } from "./services/api";

export default function App() {
  const [analysisData, setAnalysisData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleAnalyze = async (url) => {
    setIsLoading(true);
    setError(null);
    setAnalysisData(null);

    try {
      const result = await analyzeVideo(url);
      setAnalysisData(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <div className="header-content">
          <h1>
            <span className="logo-icon">📈</span>
            BIST100 Video Analiz
          </h1>
          <p className="subtitle">
            NLP & Yapay Zeka ile YouTube Borsa Analizi
          </p>
        </div>
      </header>

      <main className="main-content">
        {/* Video URL Girişi */}
        <VideoInput onAnalyze={handleAnalyze} isLoading={isLoading} />

        {/* Hata Mesajı */}
        {error && (
          <div className="error-card">
            <span>❌</span>
            <p>{error}</p>
          </div>
        )}

        {/* Analiz Sonuçları */}
        {analysisData && (
          <>
            <AnalysisResult data={analysisData} />
            <ChatBot videoId={analysisData.video_id} onSendMessage={chatWithVideo} />
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="app-footer">
        <p>NLP Dersi Projesi — FastAPI + React + Gemini AI</p>
      </footer>
    </div>
  );
}
