import { useState } from 'react';

const visible = (s) => s.replace(/\n/g, '↵').replace(/ /g, '·');

export default function Inspector({ message, index, info }) {
  const [layer, setLayer] = useState(-1); // -1 = last layer
  const [head, setHead] = useState(-1); // -1 = average over heads
  const step = message?.steps?.[index];

  return (
    <aside className="inspector" aria-label="Model inspector">
      <h2>Look inside</h2>
      {!step ? (
        <p className="muted">
          Click any word in an answer to see which tokens the model was choosing between, and which earlier tokens it
          paid attention to.
        </p>
      ) : (
        <>
          <Candidates step={step} />
          <Attention
            step={step}
            tokens={[...message.context, ...message.pieces.slice(0, index)]}
            info={info}
            layer={layer}
            head={head}
            onLayer={setLayer}
            onHead={setHead}
          />
        </>
      )}
      {info && (
        <dl className="model-info">
          <dt>Parameters</dt>
          <dd>{(info.params / 1e6).toFixed(2)}M</dd>
          <dt>Layers × heads</dt>
          <dd>
            {info.n_layers} × {info.n_heads}
          </dd>
          <dt>Width</dt>
          <dd>{info.d_model}</dd>
          <dt>Vocabulary</dt>
          <dd>{info.vocab_size.toLocaleString()} tokens</dd>
          <dt>Context</dt>
          <dd>{info.ctx} tokens</dd>
          {info.valLoss && (
            <>
              <dt>Validation loss</dt>
              <dd>{info.valLoss.toFixed(2)}</dd>
            </>
          )}
        </dl>
      )}
    </aside>
  );
}

function Candidates({ step }) {
  return (
    <section>
      <h3>Next-token candidates</h3>
      <ol className="candidates">
        {step.top.map((c, i) => (
          <li key={i} className={c.chosen ? 'chosen' : undefined}>
            <code>{visible(c.text)}</code>
            <span className="bar" style={{ '--w': `${(c.p * 100).toFixed(1)}%` }} />
            <span className="pct">{(c.p * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ol>
      {!step.top.some((c) => c.chosen) && (
        <p className="muted small">The sampled token was outside the top 10.</p>
      )}
    </section>
  );
}

function Attention({ step, tokens, info, layer, head, onLayer, onHead }) {
  if (!step.attention || !info) return null;
  const L = info.n_layers;
  const H = info.n_heads;
  const T = tokens.length;
  const l = layer < 0 ? L - 1 : layer;
  const weights = new Float32Array(T);
  for (let h = 0; h < H; h++) {
    if (head >= 0 && h !== head) continue;
    const base = (l * H + h) * T;
    for (let t = 0; t < T; t++) weights[t] += step.attention[base + t];
  }
  const max = Math.max(...weights);

  return (
    <section>
      <h3>Attention</h3>
      <div className="attn-controls">
        <label>
          Layer
          <select value={l} onChange={(e) => onLayer(Number(e.target.value))}>
            {Array.from({ length: L }, (_, i) => (
              <option key={i} value={i}>
                {i + 1}
              </option>
            ))}
          </select>
        </label>
        <label>
          Head
          <select value={head} onChange={(e) => onHead(Number(e.target.value))}>
            <option value={-1}>all</option>
            {Array.from({ length: H }, (_, i) => (
              <option key={i} value={i}>
                {i + 1}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="attn-tokens">
        {tokens.map((t, i) => (
          <span key={i} style={{ '--a': max > 0 ? weights[i] / max : 0 }} title={`${((weights[i] / (head < 0 ? H : 1)) * 100).toFixed(1)}%`}>
            {visible(t)}
          </span>
        ))}
      </p>
      <p className="muted small">Darker means more attention while producing the selected token.</p>
    </section>
  );
}
