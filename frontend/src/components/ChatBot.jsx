import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function ChatBot({ videoId, onSendMessage }) {
    const [question, setQuestion] = useState("");
    const [messages, setMessages] = useState([]);
    const [isLoading, setIsLoading] = useState(false);

    const handleSend = async (e) => {
        e.preventDefault();
        if (!question.trim() || isLoading) return;

        const userMsg = question.trim();
        setMessages((prev) => [...prev, { role: "user", text: userMsg }]);
        setQuestion("");
        setIsLoading(true);

        try {
            const response = await onSendMessage(videoId, userMsg);
            setMessages((prev) => [...prev, { role: "ai", text: response.answer }]);
        } catch (err) {
            setMessages((prev) => [
                ...prev,
                { role: "ai", text: `Hata: ${err.message}` },
            ]);
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className="chatbot-card">
            <div className="card-header">
                <span className="card-icon">💬</span>
                <h2>Video Hakkında Soru Sor</h2>
            </div>

            <div className="chat-messages">
                {messages.length === 0 && (
                    <div className="chat-empty">
                        <p>🤖 Video içeriği hakkında sorularınızı sorun!</p>
                        <div className="suggestion-chips">
                            {[
                                "Videoda hangi hisselerden bahsediliyor?",
                                "Genel piyasa görüşü nedir?",
                                "Teknik analiz özetini ver.",
                            ].map((s, i) => (
                                <button key={i} className="suggestion-btn" onClick={() => setQuestion(s)}>
                                    {s}
                                </button>
                            ))}
                        </div>
                    </div>
                )}

                {messages.map((msg, i) => (
                    <div key={i} className={`chat-msg ${msg.role}`}>
                        <span className="msg-avatar">{msg.role === "user" ? "👤" : "🤖"}</span>
                        <div className="msg-bubble markdown-body">
                            {msg.role === "ai" ? (
                                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                    {msg.text}
                                </ReactMarkdown>
                            ) : (
                                msg.text
                            )}
                        </div>
                    </div>
                ))}

                {isLoading && (
                    <div className="chat-msg ai">
                        <span className="msg-avatar">🤖</span>
                        <div className="msg-bubble typing">
                            <span className="dot"></span>
                            <span className="dot"></span>
                            <span className="dot"></span>
                        </div>
                    </div>
                )}
            </div>

            <form onSubmit={handleSend} className="chat-input-form">
                <input
                    type="text"
                    placeholder="Sorunuzu yazın..."
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    disabled={isLoading}
                    className="chat-input"
                />
                <button type="submit" disabled={isLoading || !question.trim()} className="send-btn">
                    ➤
                </button>
            </form>
        </div>
    );
}
