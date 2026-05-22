import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function AnalysisResult({ data }) {
    const [activeTab, setActiveTab] = useState("summary");

    const tabs = [
        { id: "summary", label: "📝 AI Özeti" },
        { id: "sentiment", label: "📊 Duygu Analizi" },
        { id: "entities", label: "🏷️ Bulunan Terimler" },
        { id: "nlp", label: "⚙️ NLP İstatistikleri" },
    ];

    return (
        <div className="analysis-result">
            <div className="tabs">
                {tabs.map((tab) => (
                    <button
                        key={tab.id}
                        className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
                        onClick={() => setActiveTab(tab.id)}
                    >
                        {tab.label}
                    </button>
                ))}
            </div>

            <div className="tab-content">
                {/* AI Özeti */}
                {activeTab === "summary" && (
                    <div className="summary-panel">
                        <div className="panel-header">
                            <h3>Finansal Özet</h3>
                            {data.summary_source && data.summary_source !== "gemini" && (
                                <span className="fallback-badge">⚠️ Yedek mod ({data.summary_source})</span>
                            )}
                        </div>
                        <div className="summary-text markdown-body">
                            {data.summary ? (
                                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                    {data.summary}
                                </ReactMarkdown>
                            ) : (
                                <p className="muted">Özet oluşturulamadı.</p>
                            )}
                        </div>
                    </div>
                )}

                {/* Duygu Analizi */}
                {activeTab === "sentiment" && data.sentiment && (
                    <div className="sentiment-panel">
                        {data.sentiment.source && data.sentiment.source !== "gemini" && (
                            <div className="fallback-badge-row">
                                <span className="fallback-badge">⚠️ Yedek mod ({data.sentiment.source})</span>
                            </div>
                        )}
                        <div className={`sentiment-badge ${data.sentiment.label.toLowerCase()}`}>
                            <span className="sentiment-icon">
                                {data.sentiment.label === "Boga" ? "🐂" : data.sentiment.label === "Ayi" ? "🐻" : "⚖️"}
                            </span>
                            <span className="sentiment-label">
                                {data.sentiment.label === "Boga" ? "Boğa" : data.sentiment.label === "Ayi" ? "Ayı" : "Nötr"}
                            </span>
                        </div>
                        <div className="sentiment-score">
                            <span>Güven Skoru</span>
                            <div className="score-bar">
                                <div
                                    className="score-fill"
                                    style={{ width: `${data.sentiment.score * 10}%` }}
                                ></div>
                            </div>
                            <span className="score-num">{data.sentiment.score}/10</span>
                        </div>
                        <p className="sentiment-explanation">{data.sentiment.explanation}</p>
                    </div>
                )}

                {/* Bulunan Terimler (NER) */}
                {activeTab === "entities" && (
                    <div className="entities-panel">
                        <h3>Tespit Edilen Finansal Varlıklar</h3>
                        {data.entities.length > 0 ? (
                            <div className="entity-grid">
                                {data.entities.map((entity, i) => (
                                    <div key={i} className={`entity-chip ${entity.type.toLowerCase().replace(/[İı]/g, "i")}`}>
                                        <span className="entity-name">{entity.entity}</span>
                                        <span className="entity-type">{entity.type}</span>
                                        <span className="entity-count">{entity.count}x</span>
                                    </div>
                                ))}
                            </div>
                        ) : (
                            <p className="muted">Terim bulunamadı.</p>
                        )}

                        {/* Yeni terim adayları */}
                        {data.new_term_candidates && data.new_term_candidates.length > 0 && (
                            <div className="new-terms">
                                <h4>🆕 Yeni Terim Adayları (Sözlüğe Eklenebilir)</h4>
                                <div className="candidate-chips">
                                    {data.new_term_candidates.map((term, i) => (
                                        <span key={i} className="candidate-chip">{term}</span>
                                    ))}
                                </div>
                            </div>
                        )}
                    </div>
                )}

                {/* NLP İstatistikleri */}
                {activeTab === "nlp" && data.nlp_result && (
                    <div className="nlp-panel">
                        <h3>NLP Pipeline Sonuçları</h3>
                        <div className="stats-grid">
                            <div className="stat-card">
                                <span className="stat-num">{data.nlp_result.token_count_original}</span>
                                <span className="stat-label">Orijinal Kelime</span>
                            </div>
                            <div className="stat-card">
                                <span className="stat-num">{data.nlp_result.token_count_cleaned}</span>
                                <span className="stat-label">Temizlenmiş Kelime</span>
                            </div>
                            <div className="stat-card">
                                <span className="stat-num">{data.nlp_result.removed_stopwords_count}</span>
                                <span className="stat-label">Çıkarılan Stop-word</span>
                            </div>
                            <div className="stat-card">
                                <span className="stat-num">
                                    {Math.round(
                                        ((data.nlp_result.token_count_original - data.nlp_result.token_count_cleaned) /
                                            data.nlp_result.token_count_original) *
                                        100
                                    )}%
                                </span>
                                <span className="stat-label">Azaltma Oranı</span>
                            </div>
                        </div>

                        {data.nlp_result.lemmatized_samples.length > 0 && (
                            <div className="lemma-section">
                                <h4>Lemmatization Örnekleri</h4>
                                <div className="lemma-chips">
                                    {data.nlp_result.lemmatized_samples.map((s, i) => (
                                        <span key={i} className="lemma-chip">{s}</span>
                                    ))}
                                </div>
                            </div>
                        )}
                    </div>
                )}
            </div>
        </div>
    );
}
