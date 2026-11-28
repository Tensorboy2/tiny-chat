// Runs the model off the main thread so the page stays responsive while generating.
import { GPT, sample } from './gpt.js';
import { Tokenizer } from './tokenizer.js';

let model = null;
let tokenizer = null;
let stopRequested = false;

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load ${url}: ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastReport = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    // Firefox delivers many small chunks; report at most ~10 times a second.
    const now = performance.now();
    if (now - lastReport > 100) {
      lastReport = now;
      onProgress(loaded, total);
    }
  }
  onProgress(loaded, total);
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out.buffer;
}

async function load(base) {
  const [manifest, tok] = await Promise.all([
    fetch(`${base}model/manifest.json`).then((r) => r.json()),
    fetch(`${base}model/tokenizer.json`).then((r) => r.json()),
  ]);
  const weights = await fetchWithProgress(`${base}model/weights.bin`, (loaded, total) =>
    postMessage({ type: 'progress', loaded, total }),
  );
  model = new GPT(manifest, weights);
  tokenizer = new Tokenizer(tok);
  postMessage({
    type: 'ready',
    info: { ...manifest.config, params: model.nParams, valLoss: manifest.val_loss, step: manifest.step },
  });
}

const nextFrame = () => new Promise((r) => setTimeout(r, 0));

async function generate({ id, prompt, temperature, topK }) {
  stopRequested = false;
  const { specials } = tokenizer;
  const { ctx } = model.config;
  let promptIds = tokenizer.encode(prompt.trim());
  const maxPrompt = Math.floor(ctx / 3);
  const truncated = promptIds.length > maxPrompt;
  if (truncated) promptIds = promptIds.slice(0, maxPrompt);
  const context = [specials['<|user|>'], ...promptIds, specials['<|assistant|>']];

  postMessage({ type: 'start', id, context: context.map((t) => tokenizer.display(t)), truncated });

  let out;
  for (let pos = 0; pos < context.length; pos++) out = model.step(context[pos], pos, pos === context.length - 1);

  const answer = [];
  const t0 = performance.now();
  let reason = 'length';
  for (let pos = context.length; ; pos++) {
    const { id: next, top } = sample(out.logits, { temperature, topK });
    const step = {
      top: top.map(({ id: t, p }) => ({ text: tokenizer.display(t), p, chosen: t === next })),
      attention: out.attention,
    };
    if (next === specials['<|endoftext|>']) {
      postMessage({ type: 'end-token', id, step });
      reason = 'eos';
      break;
    }
    answer.push(next);
    postMessage({ type: 'token', id, piece: tokenizer.display(next), text: tokenizer.decode(answer), step });
    if (pos >= ctx - 1) break;
    await nextFrame(); // lets 'stop' messages arrive and the UI repaint
    if (stopRequested) {
      reason = 'stopped';
      break;
    }
    out = model.step(next, pos, true);
  }
  const seconds = (performance.now() - t0) / 1000;
  postMessage({ type: 'done', id, reason, tokensPerSecond: answer.length / Math.max(seconds, 1e-3) });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') await load(data.base);
    else if (data.type === 'generate') await generate(data);
    else if (data.type === 'stop') stopRequested = true;
  } catch (err) {
    postMessage({ type: 'error', message: String(err?.message ?? err) });
  }
};
