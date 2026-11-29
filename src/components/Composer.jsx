import { useState } from 'react';

export default function Composer({ disabled, busy, placeholder, onSend, onStop, onClear, canClear, settings, onSettings }) {
  const [text, setText] = useState('');

  const submit = (e) => {
    e?.preventDefault();
    if (!text.trim() || busy || disabled) return;
    onSend(text);
    setText('');
  };

  return (
    <form className="composer" onSubmit={submit}>
      <div className="input-row">
        <textarea
          rows={1}
          value={text}
          disabled={disabled}
          placeholder={placeholder}
          aria-label="Message"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) submit(e);
          }}
        />
        {busy ? (
          <button type="button" className="primary" onClick={onStop}>
            Stop
          </button>
        ) : (
          <button type="submit" className="primary" disabled={disabled || !text.trim()}>
            Send
          </button>
        )}
      </div>

      <details className="settings">
        <summary>Sampling settings</summary>
        <label>
          <span>
            Temperature <output>{settings.temperature.toFixed(2)}</output>
          </span>
          <input
            type="range"
            min="0.1"
            max="1.5"
            step="0.05"
            value={settings.temperature}
            onChange={(e) => onSettings({ ...settings, temperature: Number(e.target.value) })}
          />
          <small>Lower is safer and more repetitive; higher is more creative and more chaotic.</small>
        </label>
        <label>
          <span>
            Top-k <output>{settings.topK}</output>
          </span>
          <input
            type="range"
            min="1"
            max="100"
            step="1"
            value={settings.topK}
            onChange={(e) => onSettings({ ...settings, topK: Number(e.target.value) })}
          />
          <small>Only the k most likely next tokens are considered. k = 1 is greedy decoding.</small>
        </label>
        {canClear && (
          <button type="button" className="link" onClick={onClear}>
            Clear conversation
          </button>
        )}
      </details>
    </form>
  );
}
