import { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import './index.css';

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

function App() {
  const [messages, setMessages] = useState([
    {
      sender: 'bot',
      text: 'Hello! Ask me anything about your indexed documents.',
      sources: [],
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const sendMessage = async (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    setInput('');
    setMessages((prev) => [...prev, { sender: 'user', text: trimmed }]);
    setLoading(true);

    try {
      const response = await axios.post(`${API_BASE_URL}/api/chat/`, {
        message: trimmed,
      });

      setMessages((prev) => [
        ...prev,
        {
          sender: 'bot',
          text: response.data.response,
          sources: response.data.sources || [],
        },
      ]);
    } catch (error) {
      console.error('API Error:', error);
      const serverError = error.response?.data?.error;
      setMessages((prev) => [
        ...prev,
        {
          sender: 'bot',
          text: serverError || 'Error connecting to backend server.',
          sources: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-container">
      <div className="chat-header">
        <div className="chat-title">RAG Knowledge Assistant</div>
        <div className="chat-subtitle">Document Q&amp;A powered by ChromaDB &amp; Gemini</div>
      </div>

      <div className="chat-messages">
        {messages.map((msg, index) => (
          <div key={index} className={`message ${msg.sender}`}>
            <div className="message-text">{msg.text}</div>

            {msg.sender === 'bot' && msg.sources?.length > 0 && (
              <details className="sources-details">
                <summary className="sources-summary">
                  {msg.sources.length} {msg.sources.length === 1 ? 'source' : 'sources'} retrieved
                </summary>
                <div className="sources-list">
                  {msg.sources.map((src, srcIndex) => {
                    const sourceName = src.metadata?.source;
                    const matchPct =
                      typeof src.distance === 'number'
                        ? Math.max(0, Math.min(100, Math.round((1 - src.distance) * 100)))
                        : null;

                    return (
                      <div key={srcIndex} className="source-box">
                        <div className="source-meta">
                          <span className="source-label">
                            {sourceName ? `${sourceName} · Chunk ${srcIndex + 1}` : `Chunk ${srcIndex + 1}`}
                          </span>
                          {matchPct !== null && (
                            <span className="source-badge">{matchPct}% match</span>
                          )}
                        </div>
                        <div className="source-text">{src.text}</div>
                      </div>
                    );
                  })}
                </div>
              </details>
            )}
          </div>
        ))}
        {loading && <div className="message bot thinking">Thinking...</div>}
        <div ref={messagesEndRef} />
      </div>

      <form className="chat-input-form" onSubmit={sendMessage}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question..."
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}

export default App;