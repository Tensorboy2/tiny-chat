// Runs the model off the main thread so the page stays responsive while generating.
import { GPT, sample } from './gpt.js';
import { Tokenizer } from './tokenizer.js';

let model = null;
let tokenizer = null;
let stopRequested = false;
// Tokens currently in the model's key/value cache, position by position. A new turn only feeds the
// tokens after the longest prefix it shares with this, so a conversation isn't re-read every turn.
let cached = [];

// Chat mode keeps at least this many positions free for the reply; older turns are dropped to make room.
const REPLY_ROOM = 160;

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

async function load(url) {
  const [manifest, tok] = await Promise.all([
    fetch(`${url}manifest.json`).then((r) => r.json()),
    fetch(`${url}tokenizer.json`).then((r) => r.json()),
  ]);
  const weights = await fetchWithProgress(`${url}weights.bin`, (loaded, total) =>
    postMessage({ type: 'progress', loaded, total }),
  );
  model = new GPT(manifest, weights);
  tokenizer = new Tokenizer(tok);
  cached = [];
  postMessage({
    type: 'ready',
    info: { ...manifest.config, params: model.nParams, valLoss: manifest.val_loss, step: manifest.step },
  });
}

/**
 * Token sequence for a request. turns: earlier [{role, text}] (chat mode only), then the new prompt.
 * Format: <|user|> u1 <|assistant|> a1 <|user|> u2 <|assistant|> ...
 */
function buildContext(turns, prompt) {
  const { specials } = tokenizer;
  const { ctx } = model.config;
  const USER = specials['<|user|>'];
  const ASSISTANT = specials['<|assistant|>'];
  const encodeTurn = ({ role, text }) => [role === 'user' ? USER : ASSISTANT, ...tokenizer.encode(text.trim())];

  let promptIds = tokenizer.encode(prompt.trim());
  const maxPrompt = Math.floor(ctx / 3);
  let truncated = false;
  if (promptIds.length > maxPrompt) {
    promptIds = promptIds.slice(0, maxPrompt);
    truncated = true;
  }
  const tail = [USER, ...promptIds, ASSISTANT];

  // Keep as many of the most recent exchanges as fit, dropping whole user/assistant pairs from the start.
  const history = turns.map(encodeTurn);
  let dropped = 0;
  const length = () => history.slice(dropped).reduce((n, t) => n + t.length, 0) + tail.length;
  while (dropped < history.length && length() > ctx - REPLY_ROOM) dropped += 2;
  return { ids: [...history.slice(dropped).flat(), ...tail], truncated, forgotten: Math.min(dropped, history.length) };
}

const nextFrame = () => new Promise((r) => setTimeout(r, 0));

async function generate({ id, turns, prompt, temperature, topK }) {
  stopRequested = false;
  const { specials } = tokenizer;
  const { ctx } = model.config;
  const stops = new Set([specials['<|endoftext|>'], specials['<|user|>'], specials['<|assistant|>']]);
  const { ids: context, truncated, forgotten } = buildContext(turns, prompt);

  postMessage({ type: 'start', id, context: context.map((t) => tokenizer.display(t)), truncated, forgotten });

  // Reuse the cache for the shared prefix (always re-run the last token, to get its logits).
  let same = 0;
  while (same < cached.length && same < context.length - 1 && cached[same] === context[same]) same++;
  cached = context.slice(0, same);
  let out;
  for (let pos = same; pos < context.length; pos++) {
    const last = pos === context.length - 1;
    out = model.step(context[pos], pos, last, last);
    cached.push(context[pos]);
  }

  const answer = [];
  const t0 = performance.now();
  let reason = 'length';
  for (let pos = context.length; ; pos++) {
    const { id: next, top } = sample(out.logits, { temperature, topK });
    const step = {
      top: top.map(({ id: t, p }) => ({ text: tokenizer.display(t), p, chosen: t === next })),
      attention: out.attention,
    };
    if (stops.has(next)) {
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
    cached.push(next);
  }
  const seconds = (performance.now() - t0) / 1000;
  postMessage({ type: 'done', id, reason, tokensPerSecond: answer.length / Math.max(seconds, 1e-3) });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') await load(data.url);
    else if (data.type === 'generate') await generate(data);
    else if (data.type === 'stop') stopRequested = true;
  } catch (err) {
    postMessage({ type: 'error', message: String(err?.message ?? err) });
  }
};
