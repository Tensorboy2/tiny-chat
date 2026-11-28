import { useEffect, useRef, useState } from 'react';
import { useModel } from './useModel.js';
import Composer from './components/Composer.jsx';
import Message from './components/Message.jsx';
import Inspector from './components/Inspector.jsx';

const SUGGESTIONS = [
  'Tell me a story about a dragon.',
  'Write a story using the words jump, ball and happy.',
  'Tell me a story with a plot twist.',
  'Tell me a bedtime story about a brave little mouse.',
];

export default function App() {
  const model = useModel();
  const [settings, setSettings] = useState({ temperature: 0.7, topK: 40 });
  const [selected, setSelected] = useState(null); // { id, index }
  const endRef = useRef(null);
  const busy = model.status === 'generating';
  const lastAnswer = [...model.messages].reverse().find((m) => m.role === 'assistant');

  // While streaming, follow the newest token in the inspector.
  useEffect(() => {
    if (busy && lastAnswer && lastAnswer.steps.length) {
      setSelected({ id: lastAnswer.id, index: lastAnswer.steps.length - 1 });
    }
  }, [busy, lastAnswer]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' });
  }, [lastAnswer?.pieces.length, model.messages.length]);

  const send = (prompt) => model.ask(prompt, settings);
  const selectedMessage = selected && model.messages.find((m) => m.id === selected.id);

  return (
    <div className="page">
      <header className="masthead">
        <a className="back" href="https://tensorboy2.github.io/projects/">← Sigurd Sønvisen Vargdal</a>
        <h1>Tiny Chat</h1>
        <p className="lede">
          A {model.info ? `${(model.info.params / 1e6).toFixed(1)}M` : 'tiny'}-parameter transformer, trained from
          scratch on children&rsquo;s stories and running entirely in your browser. There&rsquo;s no server and no ML
          library, just a hand-written forward pass in JavaScript.{' '}
          <a href="https://github.com/Tensorboy2/tiny-chat#how-it-works">How it works</a>
        </p>
      </header>

      <div className="layout">
        <section className="chat" aria-label="Conversation">
          <div className="messages">
            {model.status === 'loading' && (
              <div className="notice">
                <p>
                  Downloading the model…{' '}
                  {model.loaded > 0 &&
                    `${(model.loaded / 1e6).toFixed(1)}${model.total ? ` / ${(model.total / 1e6).toFixed(1)}` : ''} MB`}
                </p>
                <progress value={model.total ? model.loaded / model.total : undefined} max={1} />
              </div>
            )}
            {model.status === 'error' && <p className="notice error">Could not load the model: {model.error}</p>}

            {model.messages.length === 0 && model.status !== 'loading' && model.status !== 'error' && (
              <div className="empty">
                <p>Ask for a story. For example:</p>
                <ul className="suggestions">
                  {SUGGESTIONS.map((s) => (
                    <li key={s}>
                      <button type="button" onClick={() => send(s)} disabled={busy}>
                        {s}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {model.messages.map((m) => (
              <Message
                key={m.id}
                message={m}
                selectedIndex={selected?.id === m.id ? selected.index : null}
                onSelect={(index) => setSelected({ id: m.id, index })}
              />
            ))}
            {model.error && model.status !== 'error' && <p className="notice error">{model.error}</p>}
            <div ref={endRef} />
          </div>

          <Composer
            disabled={model.status === 'loading' || model.status === 'error'}
            busy={busy}
            onSend={send}
            onStop={model.stop}
            onClear={() => {
              model.clear();
              setSelected(null);
            }}
            canClear={model.messages.length > 0 && !busy}
            settings={settings}
            onSettings={setSettings}
          />
          <div className="version-notes">
            <p>
              <strong>Version 1: a story machine.</strong> This model has only ever read children&rsquo;s stories, so
              every message gets a story, even &ldquo;hello&rdquo;. Each message is answered on its own, without
              memory of the conversation.
            </p>
            <p>
              <strong>In progress: version 2.</strong> A larger model, trained from scratch on child-level
              conversations as well as stories, that replies to greetings and questions, remembers what you said, and
              says &ldquo;I don&rsquo;t know&rdquo; when it doesn&rsquo;t.
            </p>
          </div>
        </section>

        <Inspector message={selectedMessage} index={selected?.index} info={model.info} />
      </div>
    </div>
  );
}
